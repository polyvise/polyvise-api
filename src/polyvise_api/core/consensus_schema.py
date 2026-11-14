"""Structured-output contracts for consensus (`src/consensus/schema.ts`).

Nothing here asks a model how much the panel agrees: spread and convergence are
computed from the positions, so a model cannot flatter the result.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from .base import CamelModel, Opt
from .schema import NonEmpty
from .types import ConsensusStance


class ConsensusAgentOutput(CamelModel):
    name: NonEmpty
    lens: NonEmpty


class ConsensusPanelOutput(CamelModel):
    agents: Annotated[list[ConsensusAgentOutput], Field(min_length=3)]


class ConsensusPositionItem(CamelModel):
    agent_id: NonEmpty
    agent_name: NonEmpty
    stance: ConsensusStance
    answer: NonEmpty
    rationale: NonEmpty
    confidence: Annotated[float, Field(ge=0, le=1)]
    source_ids: list[str] = Field(default_factory=list)


class ConsensusPositionOutput(CamelModel):
    """Used for both the independent opening round and every revision round."""

    positions: Annotated[list[ConsensusPositionItem], Field(min_length=1)]


class HoldoutReason(CamelModel):
    agent_id: NonEmpty
    reason: NonEmpty


class ConsensusSummaryOutput(CamelModel):
    headline: NonEmpty
    finding: NonEmpty
    final_answer: NonEmpty
    range: NonEmpty
    agreed: list[NonEmpty] = Field(default_factory=list)
    contested: list[NonEmpty] = Field(default_factory=list)
    unresolved_uncertainties: list[NonEmpty] = Field(default_factory=list)
    #: Membership is decided by the engine from stances; this only supplies reasons.
    holdout_reasons: list[HoldoutReason] = Field(default_factory=list)
    confidence: Annotated[float, Field(ge=0, le=100)] | None = Opt()
    high_stakes_disclaimer: str | None = Opt()
