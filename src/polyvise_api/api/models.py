"""HTTP request and response bodies."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import Field

from ..core.base import CamelModel, Opt
from ..core.checkpoint import RunCheckpoint
from ..core.config import EvidenceProviderName
from ..core.schema import DebateRequestInput
from ..core.types import DebateRun, FramedDebate, ModelSnapshot, PlaceholderInfo, RunEnvelope

PositiveInt = Annotated[int, Field(gt=0)]
DebateId = Annotated[str, Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_.:-]+$")]


class RuntimeConfigOverrides(CamelModel):
    """Any subset of `DebateRuntimeConfig`, applied on top of the environment."""

    quick_model: str | None = Opt()
    deep_model: str | None = Opt()
    yes_model: str | None = Opt()
    no_model: str | None = Opt()
    judge_model: str | None = Opt()
    max_rounds: PositiveInt | None = Opt()
    llm_timeout_ms: PositiveInt | None = Opt()
    llm_max_tokens: PositiveInt | None = Opt()
    llm_max_attempts: PositiveInt | None = Opt()
    api_retry_base_delay_ms: PositiveInt | None = Opt()
    evidence_provider: EvidenceProviderName | None = Opt()
    enable_mock_llm: bool | None = Opt()
    allow_deterministic_fallbacks: bool | None = Opt()
    use_strict_json_schema: bool | None = Opt()
    model_options: list[str] | None = Opt()


class RoutingRule(CamelModel):
    """Route any role containing one of `contains` (case-insensitive) to `model`."""

    contains: Annotated[list[Annotated[str, Field(min_length=1)]], Field(min_length=1)]
    model: Annotated[str, Field(min_length=1, max_length=120)]


class ModelRouting(CamelModel):
    """Per-call model routing that replaces the slot-based default.

    Rules are checked in order; the first match wins. `defaultModel` applies to
    roles no rule matches; without it, the normal slot routing applies.
    """

    rules: list[RoutingRule] = Field(default_factory=list)
    default_model: Annotated[str, Field(min_length=1, max_length=120)] | None = Opt()


class PromptPolicy(CamelModel):
    """Product-level prompt additions, applied to every model call of a run.

    JSON prompts (the Hybrid Council's) get `fields` merged in and their `rules`
    array edited. Plain-text prompts (consensus, panel, follow-ups) get each
    string in `fields` appended as its own paragraph.
    """

    fields: dict[str, Any] = Field(default_factory=dict)
    append_rules: list[str] = Field(default_factory=list)
    remove_rules_starting_with: list[str] = Field(default_factory=list)
    rules_by_schema: dict[str, list[str]] = Field(default_factory=dict)
    rules_by_round: dict[str, list[str]] = Field(default_factory=dict)


class CallbackProvider(CamelModel):
    """Delegate every model call to an app-owned HTTPS endpoint (host must be allowlisted)."""

    url: Annotated[str, Field(min_length=8, max_length=2000)]
    headers: dict[str, str] = Field(default_factory=dict)
    timeout_ms: PositiveInt | None = Opt()


class ProviderOptions(CamelModel):
    routing: ModelRouting | None = Opt()
    prompt_policy: PromptPolicy | None = Opt()
    callback: CallbackProvider | None = Opt()


class RunOptions(CamelModel):
    #: Emit each completed speaker batch as its own `turns` event.
    stream_turns: bool = False
    #: Resume from a checkpoint returned by an earlier failed attempt.
    checkpoint: RunCheckpoint | None = Opt()
    #: Also stream `checkpoint` events (SSE endpoint only).
    include_checkpoints: bool = False
    #: Return Hybrid Council runs in the shared envelope instead of the flat `DebateRun`.
    envelope: bool = False
    config: RuntimeConfigOverrides | None = Opt()
    provider: ProviderOptions | None = Opt()


class RunRequest(CamelModel):
    request: DebateRequestInput
    debate_id: DebateId | None = Opt()
    options: RunOptions = Field(default_factory=RunOptions)


class RunFailure(CamelModel):
    message: str
    #: A short, user-presentable description (model, step, and why).
    summary: str
    step: str
    failed_step: str | None = Opt()
    model: str | None = Opt()
    snapshot: ModelSnapshot | None = Opt()
    checkpoint: RunCheckpoint | None = Opt()


AnyRun = Union[DebateRun, RunEnvelope]


class RunResponse(CamelModel):
    debate_id: str
    framed: FramedDebate
    run: AnyRun
    checkpoint: RunCheckpoint


class JobStartResponse(CamelModel):
    debate_id: str
    attempt: int
    status: str
    framed: FramedDebate


class JobStatus(CamelModel):
    debate_id: str
    attempt: int
    status: Literal["running", "complete", "failed"]
    mode: str
    framed: FramedDebate
    created_at: str
    updated_at: str
    run: AnyRun | None = Opt()
    failure: RunFailure | None = Opt()
    resumable: bool = False


class ResumeRequest(CamelModel):
    #: The attempt the caller saw fail. A stale value is rejected so one retry click starts one worker.
    attempt: int | None = Opt()


class FrameRequest(CamelModel):
    subject: str
    context: str | None = Opt()
    mode: Literal["hybrid_council", "consensus", "advisory_panel"] | None = Opt()


class RoutingRequest(CamelModel):
    #: Roles as they appear on a run's `ModelSnapshot.role`.
    roles: Annotated[list[Annotated[str, Field(min_length=1, max_length=200)]], Field(min_length=1, max_length=500)]
    config: RuntimeConfigOverrides | None = Opt()


class GenerateRequest(CamelModel):
    role: Annotated[str, Field(min_length=1, max_length=200)]
    schema_name: Annotated[str, Field(min_length=1, max_length=120)]
    prompt: Annotated[str, Field(min_length=1)]
    json_schema: dict[str, Any] | None = Opt()
    fallback: Any = Opt()
    model: Annotated[str, Field(min_length=1, max_length=120)] | None = Opt()
    session_id: str | None = Opt()
    max_attempts: PositiveInt | None = Opt()
    #: Validate (and repair) against a registered schema, e.g. `finalSummaryOutput`.
    validate_with: str | None = Opt()
    config: RuntimeConfigOverrides | None = Opt()
    provider: ProviderOptions | None = Opt()


class GenerateResponse(CamelModel):
    data: Any
    snapshot: ModelSnapshot
    placeholder: PlaceholderInfo | None = Opt()


class LabRequest(CamelModel):
    prompt: Annotated[str, Field(min_length=4, max_length=2000)]
    models: Annotated[list[str], Field(min_length=1)]


class LabAnswer(CamelModel):
    model: str
    answer: str | None
    latency_ms: float | None = Opt()
    prompt_tokens: float | None = Opt()
    completion_tokens: float | None = Opt()
    estimated_cost_usd: float | None = Opt()
    failure: str | None = Opt()


class LabResponse(CamelModel):
    answers: list[LabAnswer]


class FollowupAnswerRequest(CamelModel):
    question: str
    #: The deterministic answer to use when generation fails (the app's own copy).
    fallback_answer: Annotated[str, Field(min_length=1)]
    #: Extra prompt context (subject, summary, sources, turns…), merged into the prompt object.
    context: dict[str, Any] = Field(default_factory=dict)
    config: RuntimeConfigOverrides | None = Opt()
    provider: ProviderOptions | None = Opt()


class FollowupAnswerResponse(CamelModel):
    answer: str
    generated: bool
    snapshot: ModelSnapshot | None = Opt()
    failure: str | None = Opt()


class SchemaValidationRequest(CamelModel):
    data: Any = None


class ValidationIssue(CamelModel):
    path: list[str]
    message: str


class SchemaValidationResponse(CamelModel):
    valid: bool
    data: Any = Opt()
    issues: list[ValidationIssue] | None = Opt()


class ManifestRequest(CamelModel):
    run_date: str
    provider: Literal["google_cloud", "cloudflare", "hostinger", "other"]
    artifacts: list[dict[str, Any]] | None = Opt()
    generated_at: str | None = Opt()
    environment: Literal["local", "staging", "production"] | None = Opt()
    status: Literal["complete", "partial", "failed"] | None = Opt()
    base_path: str | None = Opt()
    notes: list[str] | None = Opt()


class ConvertRequest(CamelModel):
    run: dict[str, Any]


__all__ = [
    "AnyRun",
    "CallbackProvider",
    "ConvertRequest",
    "FollowupAnswerRequest",
    "FollowupAnswerResponse",
    "FrameRequest",
    "GenerateRequest",
    "GenerateResponse",
    "JobStartResponse",
    "JobStatus",
    "LabAnswer",
    "LabRequest",
    "LabResponse",
    "ManifestRequest",
    "ModelRouting",
    "PromptPolicy",
    "ProviderOptions",
    "ResumeRequest",
    "RoutingRequest",
    "RoutingRule",
    "RunFailure",
    "RunOptions",
    "RunRequest",
    "RunResponse",
    "RuntimeConfigOverrides",
    "SchemaValidationRequest",
    "SchemaValidationResponse",
    "ValidationIssue",
]
