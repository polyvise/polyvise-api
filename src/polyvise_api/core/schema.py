"""Validation schemas — a port of `src/debate/schema.ts`.

Request schemas trim strings and apply defaults exactly as the zod schemas do,
and they raise the same human-readable messages the apps surface to users.
Structured-output schemas validate what a model returned; their JSON Schema
(`model_json_schema(by_alias=True)`) is what gets sent to the provider.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field, field_validator
from pydantic_core import PydanticCustomError

from .base import CamelModel, Opt
from .types import (
    CouncilSize,
    DebateMode,
    DebateRequest,
    DebateRound,
    EvidenceMode,
    PanelLensId,
    PerspectiveSide,
    Recommendation,
    ScoreCategoryName,
)

NonEmpty = Annotated[str, Field(min_length=1)]


def _trimmed(value: Any, *, min_len: int | None, max_len: int | None, too_short: str, too_long: str) -> Any:
    if not isinstance(value, str):
        return value  # let the str type report the error
    trimmed = value.strip()
    if min_len is not None and len(trimmed) < min_len:
        raise PydanticCustomError("string_too_short", too_short)
    if max_len is not None and len(trimmed) > max_len:
        raise PydanticCustomError("string_too_long", too_long)
    return trimmed


# --------------------------------------------------------------- request input


class ModelSelectionInput(CamelModel):
    yes: str | None = Opt()
    no: str | None = Opt()
    quick: str | None = Opt()
    deep: str | None = Opt()
    judge: str | None = Opt()

    @field_validator("yes", "no", "quick", "deep", "judge", mode="before")
    @classmethod
    def _model_slot(cls, value: Any) -> Any:
        if value is None:
            return value
        return _trimmed(
            value,
            min_len=1,
            max_len=120,
            too_short="Model id cannot be empty.",
            too_long="Model id is unusually long.",
        )


class ConsensusOptionsInput(CamelModel):
    agent_count: Annotated[int, Field(ge=3, le=7)] | None = Opt()
    rounds: Annotated[int, Field(ge=2, le=5)] | None = Opt()
    convergence_threshold: Annotated[float, Field(ge=0, le=1)] | None = Opt()


class AdvisoryPanelOptionsInput(CamelModel):
    lenses: Annotated[list[PanelLensId], Field(min_length=2, max_length=4)] | None = Opt()


class DevOptionsInput(CamelModel):
    live_apis: bool | None = Opt()


class DebateRequestInput(CamelModel):
    """`debateRequestSchema`: what a client may send to start a run."""

    subject: str
    context: str | None = Opt()
    # Defaults to hybrid_council so a request that predates the other modes
    # still parses to exactly what it used to mean.
    mode: DebateMode = "hybrid_council"
    evidence: EvidenceMode = "cited"
    models: ModelSelectionInput | None = Opt()
    # Defaults to "quartet" so legacy callers keep the canonical 2+2+judge shape.
    council_size: CouncilSize = "quartet"
    consensus: ConsensusOptionsInput | None = Opt()
    panel: AdvisoryPanelOptionsInput | None = Opt()
    dev_options: DevOptionsInput | None = Opt()

    @field_validator("subject", mode="before")
    @classmethod
    def _subject(cls, value: Any) -> Any:
        return _trimmed(
            value,
            min_len=4,
            max_len=600,
            too_short="Enter at least a short subject.",
            too_long="Keep the subject under 600 characters.",
        )

    @field_validator("context", mode="before")
    @classmethod
    def _context(cls, value: Any) -> Any:
        if value is None:
            return value
        return _trimmed(value, min_len=None, max_len=1600, too_short="", too_long="Keep context under 1600 characters.")

    def to_request(self) -> DebateRequest:
        return DebateRequest.model_validate(self.model_dump(by_alias=True))


def parse_debate_request(data: Any) -> DebateRequest:
    """`debateRequestSchema.parse` — raises `pydantic.ValidationError` on bad input."""
    return DebateRequestInput.model_validate(data).to_request()


class FollowupRequest(CamelModel):
    question: str

    @field_validator("question", mode="before")
    @classmethod
    def _question(cls, value: Any) -> Any:
        return _trimmed(
            value,
            min_len=4,
            max_len=700,
            too_short="String must contain at least 4 character(s)",
            too_long="String must contain at most 700 character(s)",
        )


class FeedbackRequest(CamelModel):
    message: str
    debate_id: str | None = Opt()
    page_path: str | None = Opt()

    @field_validator("message", mode="before")
    @classmethod
    def _message(cls, value: Any) -> Any:
        return _trimmed(
            value,
            min_len=1,
            max_len=2000,
            too_short="Feedback cannot be empty.",
            too_long="Keep feedback under 2000 characters.",
        )

    @field_validator("debate_id", mode="before")
    @classmethod
    def _debate_id(cls, value: Any) -> Any:
        if value is None:
            return value
        return _trimmed(
            value, min_len=None, max_len=80, too_short="", too_long="String must contain at most 80 character(s)"
        )

    @field_validator("page_path", mode="before")
    @classmethod
    def _page_path(cls, value: Any) -> Any:
        if value is None:
            return value
        return _trimmed(
            value, min_len=None, max_len=500, too_short="", too_long="String must contain at most 500 character(s)"
        )


# ------------------------------------------------------- structured LLM output


class StanceScoutOutput(CamelModel):
    name: NonEmpty
    model: NonEmpty
    lens: NonEmpty
    side: PerspectiveSide
    thesis: NonEmpty
    assumptions: Annotated[list[NonEmpty], Field(min_length=1)]
    strongest_arguments: Annotated[list[NonEmpty], Field(min_length=1)]


class ScoutOutput(CamelModel):
    scouts: Annotated[list[StanceScoutOutput], Field(min_length=3)]


class ClaimOutputItem(CamelModel):
    side: PerspectiveSide
    text: NonEmpty
    warrant: NonEmpty
    evidence_source_ids: list[str] = Field(default_factory=list)
    confidence: Annotated[float, Field(ge=0, le=1)]


class ClaimOutput(CamelModel):
    claims: Annotated[list[ClaimOutputItem], Field(min_length=2)]


class DebateTurnOutputItem(CamelModel):
    round: DebateRound
    agent_id: NonEmpty
    agent_name: NonEmpty
    side: PerspectiveSide
    content: NonEmpty
    claim_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


class DebateTurnOutput(CamelModel):
    turns: Annotated[list[DebateTurnOutputItem], Field(min_length=1)]


class ScoreCategoryOutput(CamelModel):
    name: ScoreCategoryName
    pro: Annotated[float, Field(ge=0, le=10)]
    con: Annotated[float, Field(ge=0, le=10)]
    note: NonEmpty


class JudgeScorecardOutput(CamelModel):
    recommendation: Recommendation
    confidence: Annotated[float, Field(ge=0, le=1)]
    categories: Annotated[list[ScoreCategoryOutput], Field(min_length=1)]


class FinalSummaryOutput(CamelModel):
    headline: NonEmpty
    recommendation: NonEmpty
    strongest_pro: list[NonEmpty] = Field(default_factory=list)
    strongest_con: list[NonEmpty] = Field(default_factory=list)
    unresolved_uncertainties: list[NonEmpty] = Field(default_factory=list)
    what_would_change_mind: list[NonEmpty] = Field(default_factory=list)
    confidence: Annotated[float, Field(ge=0, le=100)] | None = Opt()
    high_stakes_disclaimer: str | None = Opt()


class FollowupOutput(CamelModel):
    answer: NonEmpty
