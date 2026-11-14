"""The durable workflow boundary (`src/workflows/debate-workflow.ts`)."""

from __future__ import annotations

from typing import Protocol

from .debate_engine import frame_debate_request, run_hybrid_council_debate
from .types import DebateRequest, DebateRun

DEBATE_WORKFLOW_STEPS = (
    "frame",
    "scout",
    "team_builder",
    "evidence",
    "opening",
    "cross_exam",
    "rebuttal",
    "judge",
    "persist",
)

INNGEST_IMPLEMENTATION_NOTE = (
    "Production deployment should map debateWorkflowSteps to an Inngest function with retries per step, fan-out for "
    "stance scouts, and persisted step output."
)


class DurableWorkflowAdapter(Protocol):
    async def enqueue_debate(self, request: DebateRequest) -> dict: ...

    async def get_run(self, debate_id: str) -> DebateRun | None: ...


async def run_debate_workflow_inline(debate_id: str, request: DebateRequest) -> DebateRun:
    return await run_hybrid_council_debate(debate_id, request, frame_debate_request(request))
