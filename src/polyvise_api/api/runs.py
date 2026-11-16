"""Running deliberations on behalf of HTTP callers, inline or as background jobs."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..core import consensus_engine, debate_engine, panel_engine
from ..core.base import CamelModel, to_jsonable
from ..core.checkpoint import RunCheckpoint
from ..core.config import DebateRuntimeConfig, load_debate_runtime_config
from ..core.consensus_engine import ConsensusExecutionOptions, run_consensus
from ..core.debate_engine import DebateExecutionOptions, frame_debate_request, run_hybrid_council_debate
from ..core.dispatch import to_run_envelope
from ..core.execution import now
from ..core.llm import LlmProviderFailure
from ..core.panel_engine import AdvisoryPanelExecutionOptions, run_advisory_panel
from ..core.types import DebateRequest, DebateRun, FramedDebate, ModelSnapshot, RunEnvelope
from .models import RunFailure, RunOptions, RunRequest, RuntimeConfigOverrides
from .providers import build_provider
from .settings import ApiSettings

logger = logging.getLogger("polyvise.api.runs")

Emit = Callable[[str, Any], None]
"""Receives `(event_name, json_payload)`; event_name is a live event `kind` or `checkpoint`."""


def new_debate_id() -> str:
    return f"debate_{uuid.uuid4().hex[:10]}"


def apply_overrides(config: DebateRuntimeConfig, overrides: RuntimeConfigOverrides | None) -> DebateRuntimeConfig:
    if not overrides:
        return config
    changes = {name: value for name, value in overrides if value is not None}
    return config.with_(**changes)


def config_for_run(
    request: DebateRequest, overrides: RuntimeConfigOverrides | None, settings: ApiSettings
) -> DebateRuntimeConfig:
    """Environment config → caller overrides → the request's model slots → dev overrides."""
    config = apply_overrides(load_debate_runtime_config(), overrides)
    if request.mode == "consensus":
        config = consensus_engine.config_for_request(config, request)
    elif request.mode == "advisory_panel":
        config = panel_engine.config_for_request(config, request)
    else:
        config = debate_engine.config_for_request(config, request)
    # Both apps let a non-production caller opt one run into live APIs.
    if not settings.production and request.dev_options and request.dev_options.live_apis:
        config = config.with_(evidence_provider="tavily", enable_mock_llm=False, allow_deterministic_fallbacks=False)
    return config


@dataclass
class RunOutcome:
    framed: FramedDebate
    run: DebateRun | RunEnvelope
    checkpoint: RunCheckpoint
    #: The engine's `complete` live event; callers publish it once they have stored the run.
    complete_event: dict | None = None


class RunFailed(Exception):
    def __init__(self, failure: RunFailure, cause: BaseException):
        super().__init__(failure.message)
        self.failure = failure
        self.cause = cause


_STAGE_LABELS = {
    "framing": "question framing",
    "researching": "evidence gathering",
}


def describe_failure(
    error: BaseException, last_stage: str | None, mode: str, checkpoint: RunCheckpoint | None
) -> RunFailure:
    snapshot: ModelSnapshot | None = error.snapshot if isinstance(error, LlmProviderFailure) else None
    labels = dict(_STAGE_LABELS)
    labels["debating"] = (
        "panel advice" if mode == "advisory_panel" else "perspective responses" if mode == "consensus" else "debate"
    )
    labels["judging"] = (
        "panel chair" if mode == "advisory_panel" else "consensus summary" if mode == "consensus" else "judge review"
    )
    step = (snapshot.role if snapshot else None) or (labels.get(last_stage) if last_stage else None) or "run setup"
    raw = (snapshot.failure if snapshot else None) or str(error) or "The run could not finish."
    timed_out = bool(re.search(r"abort|timed?\s*out|timeout", raw, re.I))
    prefix = (
        f"{snapshot.model} {'timed out' if timed_out else 'failed'}"
        if snapshot and snapshot.model
        else "The run failed"
    )
    if re.search(r"structured output validation failed", raw, re.I):
        detail = "The model returned an answer that did not match the required format."
    elif re.search(r"openrouter_api_key", raw, re.I):
        detail = "The model provider is not configured."
    else:
        detail = raw
    summary = f"{prefix} during {step}.{' Try a faster model or try again later.' if timed_out else f' {detail}'}"[:500]
    return RunFailure(
        message=str(error) or raw,
        summary=summary,
        step=step,
        failed_step=checkpoint.failed_step if checkpoint else None,
        model=snapshot.model if snapshot else None,
        snapshot=snapshot,
        checkpoint=checkpoint,
    )


async def execute_run(
    debate_id: str,
    request: DebateRequest,
    options: RunOptions,
    settings: ApiSettings,
    emit: Emit | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> RunOutcome:
    """Run one deliberation in any mode. Raises `RunFailed` with a resumable checkpoint."""
    framed = frame_debate_request(request)
    config = config_for_run(request, options.config, settings)
    provider = build_provider(config, options.provider, settings.callback_hosts, transport)
    mode = request.mode or "hybrid_council"
    latest: dict[str, Any] = {"checkpoint": options.checkpoint, "stage": None}

    def live(event: CamelModel) -> None:
        payload = event.dump()
        if payload.get("kind") == "stage":
            latest["stage"] = payload.get("status")
        if payload.get("kind") == "complete":
            # Held back until the run is assembled, so a client that stops
            # listening at `complete` can already fetch the finished run.
            latest["complete"] = payload
            return
        if emit:
            emit(payload["kind"], payload)

    def save(checkpoint: RunCheckpoint) -> None:
        latest["checkpoint"] = checkpoint
        if emit and options.include_checkpoints:
            emit("checkpoint", checkpoint.dump())

    try:
        if mode == "consensus":
            run: DebateRun | RunEnvelope = await run_consensus(
                debate_id,
                request,
                framed,
                ConsensusExecutionOptions(
                    provider=provider, config=config, emit=live, checkpoint=options.checkpoint, on_checkpoint=save
                ),
            )
        elif mode == "advisory_panel":
            run = await run_advisory_panel(
                debate_id,
                request,
                framed,
                AdvisoryPanelExecutionOptions(
                    provider=provider, config=config, emit=live, checkpoint=options.checkpoint, on_checkpoint=save
                ),
            )
        else:
            flat = await run_hybrid_council_debate(
                debate_id,
                request,
                framed,
                DebateExecutionOptions(
                    provider=provider,
                    config=config,
                    emit=live,
                    stream_turns=options.stream_turns,
                    checkpoint=options.checkpoint,
                    on_checkpoint=save,
                ),
            )
            run = to_run_envelope(flat) if options.envelope else flat
    except Exception as error:  # noqa: BLE001 - every failure is reported, then re-raised as RunFailed
        failure = describe_failure(error, latest["stage"], mode, latest["checkpoint"])
        logger.warning(
            "[polyvise.run.failed] %s",
            {
                "debateId": debate_id,
                "mode": mode,
                "step": failure.step,
                "model": failure.model,
                "reason": failure.summary,
            },
        )
        raise RunFailed(failure, error) from error

    checkpoint = latest["checkpoint"]
    assert checkpoint is not None  # every run persists at least the frame step
    return RunOutcome(framed=framed, run=run, checkpoint=checkpoint, complete_event=latest.get("complete"))


# -------------------------------------------------------------- background jobs


@dataclass
class Job:
    debate_id: str
    request: DebateRequest
    options: RunOptions
    framed: FramedDebate
    created_at: str
    updated_at: str
    attempt: int = 0
    status: str = "running"
    buffer: list[tuple[str, Any]] = field(default_factory=list)
    listeners: set[asyncio.Queue] = field(default_factory=set)
    run: DebateRun | RunEnvelope | None = None
    failure: RunFailure | None = None
    checkpoint: RunCheckpoint | None = None
    task: asyncio.Task | None = None
    expiry: asyncio.TimerHandle | None = None

    @property
    def terminal(self) -> bool:
        return self.status != "running"

    def publish(self, name: str, payload: Any) -> None:
        self.buffer.append((name, payload))
        for queue in list(self.listeners):
            queue.put_nowait((name, payload))


class JobConflict(Exception):
    pass


class JobRegistry:
    """In-memory run registry with replay for late subscribers.

    This is the event bus both apps keep in process: a subscriber first gets
    every buffered event of the current attempt, then live ones until the
    attempt ends with `complete` or `error`.
    """

    def __init__(self, settings: ApiSettings, transport: httpx.AsyncBaseTransport | None = None):
        self.settings = settings
        self.transport = transport
        self.jobs: dict[str, Job] = {}

    def get(self, debate_id: str) -> Job | None:
        return self.jobs.get(debate_id)

    def start(self, body: RunRequest) -> Job:
        request = body.request.to_request()
        debate_id = body.debate_id or new_debate_id()
        existing = self.jobs.get(debate_id)
        if existing and not existing.terminal:
            raise JobConflict("A run with this debateId is already in progress.")
        stamp = now()
        job = Job(
            debate_id=debate_id,
            request=request,
            options=body.options,
            framed=frame_debate_request(request),
            created_at=stamp,
            updated_at=stamp,
            checkpoint=body.options.checkpoint,
        )
        if existing and existing.expiry:
            existing.expiry.cancel()
        self.jobs[debate_id] = job
        self._launch(job)
        return job

    def resume(self, debate_id: str, attempt: int | None) -> Job:
        job = self.jobs.get(debate_id)
        if job is None:
            raise KeyError(debate_id)
        if not job.terminal:
            raise JobConflict("This run is still in progress.")
        if job.status == "complete":
            raise JobConflict("This run already completed.")
        if attempt is not None and attempt != job.attempt:
            raise JobConflict("That attempt has ended. Retry the latest attempt instead.")
        if job.checkpoint is None:
            raise JobConflict("This run has no saved steps to resume.")
        if job.expiry:
            job.expiry.cancel()
            job.expiry = None
        job.attempt += 1
        job.status = "running"
        job.failure = None
        # Never replay a previous attempt's failure into a resumed stream: the
        # engine re-emits every completed step from the checkpoint anyway.
        job.buffer = []
        job.updated_at = now()
        self._launch(job)
        return job

    def _launch(self, job: Job) -> None:
        options = job.options.model_copy(update={"checkpoint": job.checkpoint, "include_checkpoints": False})

        def emit(name: str, payload: Any) -> None:
            job.publish(name, payload)

        async def work() -> None:
            try:
                outcome = await execute_run(
                    job.debate_id, job.request, options, self.settings, emit, transport=self.transport
                )
                job.run, job.checkpoint, job.status = outcome.run, outcome.checkpoint, "complete"
                if outcome.complete_event:
                    job.publish("complete", outcome.complete_event)
            except RunFailed as failed:
                job.failure = failed.failure
                job.checkpoint = failed.failure.checkpoint or job.checkpoint
                job.status = "failed"
                if failed.failure.snapshot:
                    job.publish(
                        "model_snapshot", {"kind": "model_snapshot", "snapshot": failed.failure.snapshot.dump()}
                    )
                job.publish("error", {"kind": "error", "message": failed.failure.summary})
            except asyncio.CancelledError:
                job.status = "failed"
                raise
            finally:
                job.updated_at = now()
                for queue in list(job.listeners):
                    queue.put_nowait(None)
                self._schedule_expiry(job)

        job.task = asyncio.get_running_loop().create_task(work())

    def _schedule_expiry(self, job: Job) -> None:
        loop = asyncio.get_running_loop()

        def expire() -> None:
            if self.jobs.get(job.debate_id) is job and job.terminal:
                del self.jobs[job.debate_id]

        job.expiry = loop.call_later(self.settings.job_ttl_seconds, expire)

    def subscribe(self, job: Job) -> tuple[list[tuple[str, Any]], asyncio.Queue | None]:
        """Returns the replay buffer and, unless the attempt already ended, a live queue."""
        replay = list(job.buffer)
        if job.terminal:
            return replay, None
        queue: asyncio.Queue = asyncio.Queue()
        job.listeners.add(queue)
        return replay, queue

    def unsubscribe(self, job: Job, queue: asyncio.Queue | None) -> None:
        if queue is not None:
            job.listeners.discard(queue)

    async def shutdown(self) -> None:
        tasks = [job.task for job in self.jobs.values() if job.task and not job.task.done()]
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        for job in self.jobs.values():
            if job.expiry:
                job.expiry.cancel()


def sse(name: str, payload: Any, event_id: str | None = None) -> bytes:
    data = json.dumps(to_jsonable(payload), ensure_ascii=False, separators=(",", ":"))
    prefix = f"id: {event_id}\n" if event_id else ""
    return f"{prefix}event: {name}\ndata: {data}\n\n".encode()
