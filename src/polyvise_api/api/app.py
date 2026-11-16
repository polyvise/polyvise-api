"""The Polyvise HTTP API."""

from __future__ import annotations

import asyncio
import hmac
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ValidationError

from .. import __version__
from ..core.base import js_stringify
from ..core.catalog import get_available_models, get_known_model, get_known_models
from ..core.checkpoint import CheckpointMismatchError, RunCheckpoint
from ..core.config import (
    label_for_model,
    load_debate_runtime_config,
    model_options_from_config,
    model_roster_from_config,
)
from ..core.consensus_schema import ConsensusPanelOutput, ConsensusPositionOutput, ConsensusSummaryOutput
from ..core.debate_engine import frame_debate_request, product_notes
from ..core.dispatch import to_debate_run, to_run_envelope
from ..core.execution import generate_structured, now
from ..core.llm import LlmProviderFailure, LlmRequest, OpenRouterLlmProvider, model_for_role_from_config
from ..core.panel_schema import PanelAdviceOutput, PanelChairOutput
from ..core.publishing import (
    DailyPublishManifest,
    PublishArtifact,
    create_daily_publish_manifest,
    default_daily_artifacts,
)
from ..core.schema import (
    ClaimOutput,
    DebateRequestInput,
    DebateTurnOutput,
    FeedbackRequest,
    FinalSummaryOutput,
    FollowupOutput,
    FollowupRequest,
    JudgeScorecardOutput,
    ScoutOutput,
)
from ..core.types import DebateRecord, DebateRequest, DebateRun, RunEnvelope, UserFeedback
from ..core.workflow import DEBATE_WORKFLOW_STEPS, INNGEST_IMPLEMENTATION_NOTE
from .models import (
    ConvertRequest,
    FollowupAnswerRequest,
    FollowupAnswerResponse,
    FrameRequest,
    GenerateRequest,
    GenerateResponse,
    JobStartResponse,
    JobStatus,
    LabAnswer,
    LabRequest,
    LabResponse,
    ManifestRequest,
    ModelRouting,
    ResumeRequest,
    RoutingRequest,
    RunRequest,
    RunResponse,
    SchemaValidationRequest,
    SchemaValidationResponse,
    ValidationIssue,
)
from .providers import ProviderConfigurationError, RoutedLlmProvider, build_provider
from .runs import JobConflict, JobRegistry, RunFailed, apply_overrides, config_for_run, execute_run, new_debate_id, sse
from .settings import ApiSettings

#: Every contract an app may validate against, by its TypeScript schema name.
SCHEMAS: dict[str, type[BaseModel]] = {
    "debateRequest": DebateRequestInput,
    "followupRequest": FollowupRequest,
    "feedbackRequest": FeedbackRequest,
    "scoutOutput": ScoutOutput,
    "claimOutput": ClaimOutput,
    "debateTurnOutput": DebateTurnOutput,
    "judgeScorecardOutput": JudgeScorecardOutput,
    "finalSummaryOutput": FinalSummaryOutput,
    "followupOutput": FollowupOutput,
    "consensusPanelOutput": ConsensusPanelOutput,
    "consensusPositionOutput": ConsensusPositionOutput,
    "consensusSummaryOutput": ConsensusSummaryOutput,
    "panelAdviceOutput": PanelAdviceOutput,
    "panelChairOutput": PanelChairOutput,
    "dailyPublishManifest": DailyPublishManifest,
    "publishArtifact": PublishArtifact,
    "debateRun": DebateRun,
    "runEnvelope": RunEnvelope,
    "debateRecord": DebateRecord,
    "runCheckpoint": RunCheckpoint,
    "userFeedback": UserFeedback,
}

LAB_ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer"],
    "properties": {
        "answer": {"type": "string", "description": "A direct answer to the question in at most four sentences."}
    },
}

SSE_HEADERS = {"Cache-Control": "no-store, no-transform", "Connection": "keep-alive", "X-Accel-Buffering": "no"}


class ApiError(Exception):
    def __init__(self, status: int, message: str, **extra: Any):
        super().__init__(message)
        self.status = status
        self.message = message
        self.extra = extra


def _issues(error: ValidationError | RequestValidationError) -> list[dict[str, Any]]:
    issues = []
    for issue in error.errors():
        loc = [str(part) for part in issue.get("loc", ()) if part not in ("body",)]
        issues.append({"path": loc, "message": issue.get("msg", "Invalid value.")})
    return issues


def _dump(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", by_alias=True)
    return value


def require_api_key(request: Request) -> None:
    settings: ApiSettings = request.app.state.settings
    if not settings.api_keys:
        return
    header = request.headers.get("authorization") or ""
    key = header[7:].strip() if header.lower().startswith("bearer ") else request.headers.get("x-api-key")
    if not key or not any(hmac.compare_digest(key, candidate) for candidate in settings.api_keys):
        raise ApiError(401, "A valid API key is required.")


def _events_seen(event_id: str | None, attempt: int) -> int:
    """How many events of this attempt the caller already has, from an `<attempt>:<n>` event id."""
    seen_attempt, _, count = (event_id or "").partition(":")
    if not (seen_attempt.isdigit() and count.isdigit()) or int(seen_attempt) != attempt:
        # No id, a malformed one, or one from an earlier attempt: replay everything.
        return 0
    return int(count)


def create_app(
    settings: ApiSettings | None = None, *, http_transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    """Build the app. `http_transport` replaces outbound HTTP (tests)."""
    settings = settings or ApiSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await app.state.jobs.shutdown()

    app = FastAPI(
        title="Polyvise API",
        version=__version__,
        description="Structured, cited, multi-agent deliberation as a service: Hybrid Council debates, consensus panels and advisory panels.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.http_transport = http_transport
    app.state.jobs = JobRegistry(settings, http_transport)

    @app.exception_handler(ApiError)
    async def api_error(_request: Request, error: ApiError) -> JSONResponse:
        return JSONResponse(
            {"error": error.message, **{k: _dump(v) for k, v in error.extra.items()}}, status_code=error.status
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, error: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error": "Invalid request.", "issues": _issues(error)}, status_code=422)

    @app.exception_handler(ProviderConfigurationError)
    async def bad_provider(_request: Request, error: ProviderConfigurationError) -> JSONResponse:
        return JSONResponse({"error": str(error)}, status_code=400)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        config = load_debate_runtime_config()
        return {
            "status": "ok",
            "version": __version__,
            "production": settings.production,
            "mockLlm": config.enable_mock_llm,
        }

    api = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])

    # ------------------------------------------------------------ reference

    @api.get("/config")
    async def get_config() -> dict[str, Any]:
        config = load_debate_runtime_config()
        return {
            "config": config.dump(),
            "roster": [snapshot.dump() for snapshot in model_roster_from_config(config)],
            "production": settings.production,
            "liveApiToggleAvailable": not settings.production,
            "providers": {
                "openrouter": bool(os.environ.get("OPENROUTER_API_KEY")),
                "tavily": bool(os.environ.get("TAVILY_API_KEY")),
                "brave": bool(os.environ.get("BRAVE_SEARCH_API_KEY")),
            },
            "callbacksEnabled": bool(settings.callback_hosts),
        }

    @api.get("/model-options")
    async def get_model_options(request: Request) -> dict[str, Any]:
        options = model_options_from_config(load_debate_runtime_config())
        known = {option["id"] for option in options["options"]}
        for model_id in (request.query_params.get("include") or "").split(","):
            model_id = model_id.strip()
            if model_id and model_id not in known:
                known.add(model_id)
                options["options"].append({"id": model_id, "label": label_for_model(model_id)})
        return options

    @api.get("/models")
    async def list_models(request: Request) -> dict[str, Any]:
        models = get_known_models() if request.query_params.get("include") == "known" else get_available_models()
        return {"models": [model.dump() for model in models]}

    @api.get("/models/{model_id:path}")
    async def get_model(model_id: str) -> dict[str, Any]:
        model = get_known_model(model_id)
        if model is None:
            raise ApiError(404, "Unknown model.")
        return {"model": model.dump()}

    @api.post("/routing")
    async def routing(body: RoutingRequest) -> dict[str, Any]:
        """Which model slot, and so which model, serves each role. Lets an app check its model controls against the engine."""
        config = apply_overrides(load_debate_runtime_config(), body.config)
        slots = config.with_(
            quick_model="quick", deep_model="deep", yes_model="yes", no_model="no", judge_model="judge"
        )
        return {
            "routes": [
                {
                    "role": role,
                    "slot": model_for_role_from_config(slots, role),
                    "model": model_for_role_from_config(config, role),
                }
                for role in body.roles
            ]
        }

    @api.get("/product-notes")
    async def get_product_notes() -> dict[str, Any]:
        return {"productNotes": [note.dump() for note in product_notes()]}

    @api.get("/workflow")
    async def get_workflow() -> dict[str, Any]:
        return {"steps": list(DEBATE_WORKFLOW_STEPS), "note": INNGEST_IMPLEMENTATION_NOTE}

    # ----------------------------------------------------------- contracts

    @api.get("/schemas")
    async def list_schemas() -> dict[str, Any]:
        return {"schemas": sorted(SCHEMAS)}

    @api.get("/schemas/{name}")
    async def get_schema(name: str) -> dict[str, Any]:
        schema = SCHEMAS.get(name)
        if schema is None:
            raise ApiError(404, "Unknown schema.")
        return {"name": name, "jsonSchema": schema.model_json_schema(by_alias=True)}

    @api.post("/schemas/{name}/validate")
    async def validate_schema(name: str, body: SchemaValidationRequest) -> SchemaValidationResponse:
        schema = SCHEMAS.get(name)
        if schema is None:
            raise ApiError(404, "Unknown schema.")
        try:
            parsed = schema.model_validate(body.data)
        except ValidationError as error:
            return SchemaValidationResponse(
                valid=False, issues=[ValidationIssue.model_validate(issue) for issue in _issues(error)]
            )
        return SchemaValidationResponse(valid=True, data=parsed.model_dump(mode="json", by_alias=True))

    @api.post("/frame")
    async def frame(body: FrameRequest) -> dict[str, Any]:
        try:
            parsed = DebateRequestInput.model_validate(body.dump())
        except ValidationError as error:
            raise ApiError(422, "Invalid request.", issues=_issues(error)) from error
        return {"framed": frame_debate_request(parsed.to_request()).dump()}

    @api.post("/records")
    async def seed_record(body: DebateRequestInput, request: Request) -> dict[str, Any]:
        """The queued `DebateRecord` an app persists before a run starts."""
        parsed = body.to_request()
        framed = frame_debate_request(parsed)
        stamp = now()
        record = DebateRecord(
            id=request.query_params.get("debateId") or new_debate_id(),
            subject=framed.subject,
            context=framed.context,
            mode=body.mode,
            evidence=body.evidence,
            status="queued",
            resolution=framed.resolution,
            topic_kind=framed.topic_kind,
            high_stakes=framed.high_stakes,
            created_at=stamp,
            updated_at=stamp,
            product_notes=product_notes(),
            followups=[],
        )
        return {"record": record.dump(), "request": body.dump()}

    @api.post("/feedback")
    async def normalize_feedback(body: dict[str, Any], request: Request) -> dict[str, Any]:
        """Validate feedback and return the `UserFeedback` record to store."""
        try:
            parsed = FeedbackRequest.model_validate(body)
        except ValidationError as error:
            raise ApiError(422, "Invalid request.", issues=_issues(error)) from error
        metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
        app_name = str(body.get("app") or "").strip() or "polyvise"
        user_agent = str(body.get("userAgent") or request.headers.get("user-agent") or "").strip() or None
        feedback = UserFeedback(
            id=f"feedback_{uuid.uuid4().hex[:12]}",
            app=app_name,
            message=parsed.message,
            debate_id=parsed.debate_id or None,
            page_path=parsed.page_path or None,
            user_agent=user_agent,
            metadata=metadata,
            created_at=now(),
        )
        return {"feedback": feedback.dump()}

    @api.post("/runs/envelope")
    async def envelope(body: ConvertRequest) -> dict[str, Any]:
        try:
            run = DebateRun.model_validate(body.run)
        except ValidationError as error:
            raise ApiError(422, "Invalid run.", issues=_issues(error)) from error
        return {"run": to_run_envelope(run).dump()}

    @api.post("/runs/flatten")
    async def flatten(body: ConvertRequest) -> dict[str, Any]:
        try:
            run = to_debate_run(RunEnvelope.model_validate(body.run))
        except ValidationError as error:
            raise ApiError(422, "Invalid run.", issues=_issues(error)) from error
        except ValueError as error:
            raise ApiError(422, str(error)) from error
        return {"run": run.dump()}

    @api.get("/publishing/default-artifacts/{run_date}")
    async def default_artifacts(run_date: str) -> dict[str, Any]:
        return {"artifacts": [artifact.dump() for artifact in default_daily_artifacts(run_date)]}

    @api.post("/publishing/manifests")
    async def manifest(body: ManifestRequest) -> dict[str, Any]:
        try:
            created = create_daily_publish_manifest(
                run_date=body.run_date,
                provider=body.provider,
                artifacts=body.artifacts if body.artifacts is not None else default_daily_artifacts(body.run_date),
                generated_at=body.generated_at,
                environment=body.environment,
                status=body.status,
                base_path=body.base_path,
                notes=body.notes,
            )
        except ValidationError as error:
            raise ApiError(422, "Invalid manifest.", issues=_issues(error)) from error
        return {"manifest": created.dump()}

    # ---------------------------------------------------------------- runs

    def preflight(body: RunRequest) -> DebateRequest:
        request = body.request.to_request()
        config = config_for_run(request, body.options.config, settings)
        build_provider(config, body.options.provider, settings.callback_hosts, http_transport)
        return request

    @api.post("/runs")
    async def create_run(body: RunRequest) -> RunResponse:
        """Run to completion and return the run plus its final checkpoint."""
        request = preflight(body)
        debate_id = body.debate_id or new_debate_id()
        try:
            outcome = await execute_run(debate_id, request, body.options, settings, transport=http_transport)
        except RunFailed as failed:
            status = 409 if isinstance(failed.cause, CheckpointMismatchError) else 502
            raise ApiError(status, failed.failure.summary, debateId=debate_id, failure=failed.failure) from failed
        return RunResponse(debate_id=debate_id, framed=outcome.framed, run=outcome.run, checkpoint=outcome.checkpoint)

    @api.post("/runs/stream")
    async def stream_run(body: RunRequest) -> StreamingResponse:
        """Server-sent events: every live event, optional `checkpoint`s, then `result` + `complete` or `failure` + `error`."""
        request = preflight(body)
        debate_id = body.debate_id or new_debate_id()
        queue: asyncio.Queue = asyncio.Queue()

        def emit(name: str, payload: Any) -> None:
            queue.put_nowait((name, payload))

        async def work() -> None:
            try:
                outcome = await execute_run(debate_id, request, body.options, settings, emit, transport=http_transport)
                emit(
                    "result",
                    {
                        "debateId": debate_id,
                        "framed": outcome.framed.dump(),
                        "run": outcome.run.dump(),
                        "checkpoint": outcome.checkpoint.dump(),
                    },
                )
                if outcome.complete_event:
                    emit("complete", outcome.complete_event)
            except RunFailed as failed:
                if failed.failure.snapshot:
                    emit("model_snapshot", {"kind": "model_snapshot", "snapshot": failed.failure.snapshot.dump()})
                emit("failure", {"debateId": debate_id, **failed.failure.dump()})
                emit("error", {"kind": "error", "message": failed.failure.summary})
            finally:
                queue.put_nowait(None)

        async def events():
            task = asyncio.get_running_loop().create_task(work())
            try:
                yield sse("debate", {"debateId": debate_id})
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), settings.heartbeat_seconds)
                    except TimeoutError:
                        yield b": ping\n\n"
                        continue
                    if item is None:
                        break
                    yield sse(*item)
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)

    # ---------------------------------------------------------------- jobs

    jobs: JobRegistry = app.state.jobs

    def job_status(job: Any) -> JobStatus:
        return JobStatus(
            debate_id=job.debate_id,
            attempt=job.attempt,
            status=job.status,
            mode=job.request.mode or "hybrid_council",
            framed=job.framed,
            created_at=job.created_at,
            updated_at=job.updated_at,
            run=job.run,
            failure=job.failure.model_copy(update={"checkpoint": None}) if job.failure else None,
            resumable=job.status == "failed" and job.checkpoint is not None,
        )

    def find_job(debate_id: str) -> Any:
        job = jobs.get(debate_id)
        if job is None:
            raise ApiError(404, "Run not found.")
        return job

    @api.post("/jobs", status_code=202)
    async def start_job(body: RunRequest) -> JobStartResponse:
        """Start a run in the background. Watch it at `/v1/jobs/{debateId}/events`."""
        preflight(body)
        try:
            job = jobs.start(body)
        except JobConflict as error:
            raise ApiError(409, str(error)) from error
        return JobStartResponse(debate_id=job.debate_id, attempt=job.attempt, status=job.status, framed=job.framed)

    @api.get("/jobs/{debate_id}")
    async def get_job(debate_id: str) -> JobStatus:
        return job_status(find_job(debate_id))

    @api.get("/jobs/{debate_id}/checkpoint")
    async def get_job_checkpoint(debate_id: str) -> dict[str, Any]:
        job = find_job(debate_id)
        return {"checkpoint": job.checkpoint.dump() if job.checkpoint else None}

    @api.post("/jobs/{debate_id}/resume", status_code=202)
    async def resume_job(debate_id: str, body: ResumeRequest) -> JobStartResponse:
        """Resume a failed run from its checkpoint. Completed steps are replayed, not re-run."""
        try:
            job = jobs.resume(debate_id, body.attempt)
        except KeyError as error:
            raise ApiError(404, "Run not found.") from error
        except JobConflict as error:
            raise ApiError(409, str(error), job=job_status(jobs.get(debate_id))) from error
        return JobStartResponse(debate_id=job.debate_id, attempt=job.attempt, status=job.status, framed=job.framed)

    @api.get("/jobs/{debate_id}/events")
    async def job_events(debate_id: str, request: Request) -> StreamingResponse:
        """Replays the current attempt's events, then streams live ones. `closed` means nothing more will come.

        Every event carries an `id` of `<attempt>:<n>`. A client that lost the
        connection passes the last one it saw (`Last-Event-ID` header or
        `?after=`) and receives only what followed.
        """
        job = find_job(debate_id)
        attempt = job.attempt
        seen = _events_seen(request.query_params.get("after") or request.headers.get("last-event-id"), attempt)
        replay, queue = jobs.subscribe(job)

        async def events():
            position = 0
            try:
                for item in replay:
                    position += 1
                    if position > seen:
                        yield sse(*item, event_id=f"{attempt}:{position}")
                if queue is None:
                    yield sse("closed", {})
                    return
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), settings.heartbeat_seconds)
                    except TimeoutError:
                        yield b": ping\n\n"
                        continue
                    if item is None:
                        yield sse("closed", {})
                        return
                    position += 1
                    if position > seen:
                        yield sse(*item, event_id=f"{attempt}:{position}")
            finally:
                jobs.unsubscribe(job, queue)

        return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)

    # ---------------------------------------------------------- generation

    @api.post("/generate")
    async def generate(body: GenerateRequest) -> GenerateResponse:
        """One structured model call. With `validateWith`, output is validated and repaired like a run step."""
        config = apply_overrides(load_debate_runtime_config(), body.config)
        provider = build_provider(config, body.provider, settings.callback_hosts, http_transport)
        try:
            if body.validate_with:
                schema = SCHEMAS.get(body.validate_with)
                if schema is None:
                    raise ApiError(400, f"Unknown schema '{body.validate_with}'.")
                if body.fallback is None:
                    raise ApiError(400, "validateWith requires a fallback that matches the schema.")
                if body.model:
                    provider = RoutedLlmProvider(provider, ModelRouting(default_model=body.model))
                result = await generate_structured(
                    provider, body.role, body.schema_name, body.fallback, schema, config, body.prompt, body.session_id
                )
                return GenerateResponse(
                    data=result.data.dump(), snapshot=result.snapshot, placeholder=result.placeholder
                )
            raw = await provider.generate_structured(
                LlmRequest(
                    role=body.role,
                    schema_name=body.schema_name,
                    prompt=body.prompt,
                    json_schema=body.json_schema,
                    fallback=body.fallback,
                    session_id=body.session_id,
                    model=body.model,
                    max_attempts=body.max_attempts,
                )
            )
            return GenerateResponse(data=raw.data, snapshot=raw.snapshot)
        except ApiError:
            raise
        except LlmProviderFailure as error:
            raise ApiError(502, error.message, snapshot=error.snapshot) from error
        except ValueError as error:
            raise ApiError(400, str(error)) from error
        except Exception as error:  # noqa: BLE001
            raise ApiError(502, str(error) or "The model call failed.") from error

    @api.post("/lab")
    async def model_lab(body: LabRequest) -> LabResponse:
        """Ask several models the same question directly, without deterministic fallbacks."""
        targets = list(dict.fromkeys(model.strip() for model in body.models if model.strip()))
        if not targets:
            raise ApiError(422, "Pick at least one model.")
        if len(targets) > settings.lab_max_models:
            raise ApiError(422, f"Pick at most {settings.lab_max_models} models.")
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise ApiError(503, "The model lab needs OPENROUTER_API_KEY.")
        base = load_debate_runtime_config()

        async def ask(model: str) -> LabAnswer:
            # Address the model directly *and* pin every slot to it, so routing
            # can never answer under a different model's label.
            config = base.with_(
                quick_model=model,
                deep_model=model,
                yes_model=model,
                no_model=model,
                judge_model=model,
                allow_deterministic_fallbacks=False,
                enable_mock_llm=False,
            )
            provider = OpenRouterLlmProvider(config, transport=http_transport)
            try:
                result = await provider.generate_structured(
                    LlmRequest(
                        role="model lab",
                        model=model,
                        schema_name="labAnswerOutput",
                        prompt=body.prompt,
                        json_schema=LAB_ANSWER_SCHEMA,
                        fallback={"answer": ""},
                    )
                )
            except Exception as error:  # noqa: BLE001
                snapshot = error.snapshot if isinstance(error, LlmProviderFailure) else None
                return LabAnswer(
                    model=model,
                    answer=None,
                    latency_ms=snapshot.latency_ms if snapshot else None,
                    failure=str(error) or "The model didn't return a usable answer.",
                )
            finally:
                await provider.aclose()
            data = result.data if isinstance(result.data, dict) else {}
            answer = str(data.get("answer") or "").strip()
            snapshot = result.snapshot
            return LabAnswer(
                model=model,
                # An empty string is the fallback shape coming back untouched, not an answer.
                answer=answer or None,
                latency_ms=snapshot.latency_ms,
                prompt_tokens=snapshot.prompt_tokens,
                completion_tokens=snapshot.completion_tokens,
                estimated_cost_usd=snapshot.estimated_cost_usd,
                failure=None if answer else "The model returned an empty answer.",
            )

        return LabResponse(answers=list(await asyncio.gather(*(ask(model) for model in targets))))

    @api.post("/followups")
    async def followup(body: FollowupAnswerRequest) -> FollowupAnswerResponse:
        """Answer a follow-up question about a finished run, falling back to the app's own answer."""
        try:
            question = FollowupRequest.model_validate({"question": body.question}).question
        except ValidationError as error:
            raise ApiError(422, "Invalid request.", issues=_issues(error)) from error
        config = apply_overrides(load_debate_runtime_config(), body.config)
        provider = build_provider(config, body.provider, settings.callback_hosts, http_transport)
        fallback = {"answer": body.fallback_answer}
        prompt = {"question": question, **body.context, **fallback}
        try:
            result = await provider.generate_structured(
                LlmRequest(
                    role="follow-up answer",
                    schema_name="followupOutput",
                    prompt=js_stringify(prompt),
                    fallback=fallback,
                    json_schema=FollowupOutput.model_json_schema(by_alias=True),
                )
            )
            answer = FollowupOutput.model_validate(result.data).answer
        except Exception as error:  # noqa: BLE001 - a follow-up never fails; it falls back
            return FollowupAnswerResponse(
                answer=body.fallback_answer, generated=False, failure=str(error) or "Generation failed."
            )
        return FollowupAnswerResponse(answer=answer, generated=provider.name != "mock", snapshot=result.snapshot)

    app.include_router(api)
    return app
