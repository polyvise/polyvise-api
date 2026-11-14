"""Structured-output contracts for the advisory panel (`src/panel/schema.ts`)."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from .base import CamelModel, Opt
from .schema import NonEmpty
from .types import PanelLensId


class PanelAdviceOutput(CamelModel):
    recommendation: NonEmpty
    reasoning: NonEmpty
    key_risks: list[NonEmpty] = Field(default_factory=list)
    conditions: list[NonEmpty] = Field(default_factory=list)
    confidence: Annotated[float, Field(ge=0, le=1)]
    source_ids: list[str] = Field(default_factory=list)


class ChairAgreementOutput(CamelModel):
    point: NonEmpty
    #: Only points at least two lenses actually made.
    lens_ids: Annotated[list[PanelLensId], Field(min_length=2)]


class ChairConflictPositionOutput(CamelModel):
    lens_id: PanelLensId
    stance: NonEmpty


class ChairConflictOutput(CamelModel):
    point: NonEmpty
    positions: Annotated[list[ChairConflictPositionOutput], Field(min_length=2)]


class PanelChairOutput(CamelModel):
    headline: NonEmpty
    through_line: NonEmpty
    agreements: list[ChairAgreementOutput] = Field(default_factory=list)
    conflicts: list[ChairConflictOutput] = Field(default_factory=list)
    decision_guidance: NonEmpty
    confidence: Annotated[float, Field(ge=0, le=100)] | None = Opt()
    high_stakes_disclaimer: str | None = Opt()
