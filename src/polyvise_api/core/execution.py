"""Run machinery shared by every deliberation mode (`src/runs/execution.ts`).

Nothing in here knows what a mode does — it knows how to call a model, record
what happened, and say so honestly when the answer is deterministic filler.
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from .base import js_stringify
from .config import DebateRuntimeConfig
from .llm import LlmProvider, LlmProviderFailure, LlmRequest
from .types import (
    DebateEvent,
    DebateStatus,
    EvidenceSource,
    ModelCallAttempt,
    ModelSnapshot,
    PlaceholderInfo,
    RunTraceEntry,
    TraceStatus,
    TraceStep,
)

T = TypeVar("T")
M = TypeVar("M", bound=BaseModel)


def make_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def now() -> str:
    """ISO-8601 UTC with milliseconds, like `new Date().toISOString()`."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0


def js_round(value: float) -> int:
    """`Math.round`: halves round toward +infinity (Python's `round` is banker's)."""
    return math.floor(value + 0.5)


def _ms() -> float:
    return time.monotonic() * 1000


@dataclass
class StepResult(Generic[T]):
    message: str
    value: T
    status: TraceStatus = "ok"


StepOutcome = str | StepResult[Any]


def trace_entry(step: TraceStep, status: TraceStatus, message: str, duration_ms: float | None = None) -> RunTraceEntry:
    return RunTraceEntry(
        id=make_id("trace"),
        step=step,
        status=status,
        message=message,
        at=now(),
        duration_ms=None if duration_ms is None else round(duration_ms),
    )


async def run_step(trace: list[RunTraceEntry], step: TraceStep, execute: Callable[[], Awaitable[StepOutcome]]) -> Any:
    """Runs one workflow step, timing it and recording the outcome on the trace."""
    started = _ms()
    try:
        result = await execute()
    except Exception as error:
        trace.append(trace_entry(step, "failed", str(error) or "Workflow step failed.", _ms() - started))
        raise
    duration = _ms() - started
    if isinstance(result, str):
        trace.append(trace_entry(step, "ok", result, duration))
        return None
    trace.append(trace_entry(step, result.status, result.message, duration))
    return result.value


@dataclass
class StructuredResult(Generic[M]):
    data: M
    snapshot: ModelSnapshot
    #: Non-null means `data` IS the fallback and MUST NOT be shown as a real answer.
    placeholder: PlaceholderInfo | None


def validation_message(error: ValidationError) -> str:
    issues = [
        {"path": [str(part) for part in issue["loc"]], "message": issue["msg"]}
        for issue in error.errors(include_url=False)
    ]
    return json.dumps(issues, indent=2)


def schema_json(schema: type[BaseModel]) -> dict[str, Any]:
    return schema.model_json_schema(by_alias=True)


async def generate_structured(
    provider: LlmProvider,
    role: str,
    schema_name: str,
    fallback: Any,
    schema: type[M],
    config: DebateRuntimeConfig,
    prompt: str | None = None,
    session_id: str | None = None,
) -> StructuredResult[M]:
    """Calls a model for structured output, repairing schema-validation failures
    within one shared call budget and falling back to deterministic content when
    the provider gives up (if fallbacks are allowed)."""
    try:
        fallback_parsed = schema.model_validate(
            fallback.model_dump(by_alias=True) if isinstance(fallback, BaseModel) else fallback
        )
    except ValidationError as error:
        raise ValueError(f"Invalid deterministic fallback for {schema_name}: {validation_message(error)}") from error
    fallback_json = fallback_parsed.model_dump(mode="json", by_alias=True)

    requested_model = provider.model_for_role(role)
    last_reason = "Structured generation failed."
    last_snapshot: ModelSnapshot | None = None
    remaining = max(1, config.llm_max_attempts)
    base_prompt = prompt if prompt is not None else js_stringify(fallback_json)
    next_prompt = base_prompt
    history: list[ModelSnapshot] = []
    json_schema = schema_json(schema)

    while remaining > 0:
        try:
            result = await provider.generate_structured(
                LlmRequest(
                    role=role,
                    schema_name=schema_name,
                    prompt=next_prompt,
                    fallback=fallback_json,
                    json_schema=json_schema,
                    session_id=session_id,
                    max_attempts=remaining,
                )
            )
            remaining -= max(1, len(result.snapshot.attempts) if result.snapshot.attempts is not None else 1)
            try:
                parsed = schema.model_validate(result.data)
            except ValidationError as error:
                message = validation_message(error)
                last_reason = f"Structured output validation failed: {message}"
                attempts = result.snapshot.attempts
                if attempts:
                    attempts = [
                        entry.model_copy(update={"status": "failed", "message": last_reason})
                        if index == len(attempts) - 1
                        else entry
                        for index, entry in enumerate(attempts)
                    ]
                history.append(result.snapshot.model_copy(update={"failure": last_reason, "attempts": attempts}))
                last_snapshot = merge_call_snapshots(history, last_reason)
                next_prompt = (
                    f"{base_prompt}\n\nRepair the rejected JSON below. Fix the validation errors, keep supported "
                    "content, and return the complete corrected object.\n"
                    f"Rejected output: {js_stringify(result.data)}\nValidation errors: {message}"
                )
                continue
            history.append(result.snapshot)
            return StructuredResult(data=parsed, snapshot=merge_call_snapshots(history), placeholder=None)
        except Exception as error:  # noqa: BLE001 - mirrors the JS catch-all
            last_reason = str(error) or "Structured generation failed."
            if isinstance(error, LlmProviderFailure):
                history.append(error.snapshot)
                last_snapshot = merge_call_snapshots(history, last_reason)
            if not config.allow_deterministic_fallbacks:
                if last_snapshot:
                    raise LlmProviderFailure(last_reason, last_snapshot) from error
                raise
            break

    if not config.allow_deterministic_fallbacks:
        if last_snapshot:
            raise LlmProviderFailure(last_reason, last_snapshot)
        raise RuntimeError(last_reason)

    if last_snapshot:
        return StructuredResult(
            data=fallback_parsed,
            snapshot=last_snapshot,
            placeholder=PlaceholderInfo(requested_model=last_snapshot.model or requested_model, reason=last_reason),
        )

    return StructuredResult(
        data=fallback_parsed,
        snapshot=ModelSnapshot(
            # Role, not just schema name: several steps share a schema, and
            # `merge_model_snapshots` dedupes on id.
            id=f"fallback-{schema_name}-{_role_slug(role)}",
            provider="local",
            model=requested_model,
            role=role,
            configured=True,
            failure=last_reason,
        ),
        placeholder=PlaceholderInfo(requested_model=requested_model, reason=last_reason),
    )


def _role_slug(role: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", role, flags=re.I).lower()


def merge_call_snapshots(history: list[ModelSnapshot], failure: str | None = None) -> ModelSnapshot:
    """Include every billed/failed attempt when output validation needs a repair."""
    latest = history[-1]
    flat: list[ModelCallAttempt] = []
    for snapshot in history:
        if snapshot.attempts is not None:
            flat.extend(snapshot.attempts)
        else:
            flat.append(
                ModelCallAttempt(
                    attempt=1,
                    mode="json_object",
                    status="failed" if snapshot.failure else "ok",
                    duration_ms=snapshot.latency_ms or 0,
                    message=snapshot.failure,
                )
            )
    attempts = [attempt.model_copy(update={"attempt": index + 1}) for index, attempt in enumerate(flat)]

    def total(field: str) -> float | None:
        values = [getattr(item, field) for item in history]
        if all(value is None for value in values):
            return None
        return sum(value or 0 for value in values)

    return latest.model_copy(
        update={
            "failure": failure,
            "attempts": attempts,
            "latency_ms": sum(item.latency_ms or 0 for item in history),
            "prompt_tokens": total("prompt_tokens"),
            "completion_tokens": total("completion_tokens"),
            "estimated_cost_usd": total("estimated_cost_usd"),
        }
    )


def merge_model_snapshots(roster: list[ModelSnapshot], generated: list[ModelSnapshot]) -> list[ModelSnapshot]:
    snapshots: dict[str, ModelSnapshot] = {}
    for snapshot in [*roster, *generated]:
        snapshots[snapshot.id] = snapshot
    return list(snapshots.values())


StageCopy = dict[str, dict[str, str]]


def push_event(
    events: list[DebateEvent], debate_id: str, run_id: str, status: DebateStatus, stage_copy: StageCopy
) -> None:
    """Appends a stage event using the mode's own copy table."""
    copy = stage_copy.get(status) or {"label": status, "detail": "Run stage updated."}
    events.append(
        DebateEvent(
            id=make_id("event"),
            debate_id=debate_id,
            run_id=run_id,
            status=status,
            label=copy["label"],
            detail=copy["detail"],
            created_at=now(),
        )
    )


def build_framing_prompt(
    *,
    task: str,
    subject: str,
    resolution: str,
    context: str | None = None,
    sources: list[EvidenceSource] | None = None,
    fallback: Any = None,
) -> str:
    """The shared half of every non-debate mode's prompt."""
    lines = [f"TASK: {task}", "", f"SUBJECT: {subject}", f"RESOLUTION: {resolution}"]
    if context:
        lines.append(f"CALLER CONTEXT: {context}")
    if sources:
        lines.extend(["", "EVIDENCE (cite by id):"])
        for source in sources:
            lines.append(f"- {source.id} [{source.quality}] {source.title} — {source.publisher}: {source.snippet}")
    if fallback is not None:
        lines.extend(["", "SHAPE TO MATCH (content is placeholder, structure is not):", js_stringify(fallback)])
    return "\n".join(lines)
