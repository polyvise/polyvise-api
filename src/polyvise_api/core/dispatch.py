"""Mode dispatch and envelope conversion (`src/runs/dispatch.ts`)."""

from __future__ import annotations

from dataclasses import dataclass

from .consensus_engine import ConsensusExecutionOptions, run_consensus
from .debate_engine import DebateExecutionOptions, frame_debate_request, run_hybrid_council_debate
from .panel_engine import AdvisoryPanelExecutionOptions, run_advisory_panel
from .types import DebateRequest, DebateRun, FramedDebate, HybridCouncilResult, RunEnvelope


@dataclass
class DeliberationOptions:
    hybrid_council: DebateExecutionOptions | None = None
    consensus: ConsensusExecutionOptions | None = None
    advisory_panel: AdvisoryPanelExecutionOptions | None = None


async def run_deliberation(
    debate_id: str,
    request: DebateRequest,
    framed: FramedDebate | None = None,
    options: DeliberationOptions | None = None,
) -> RunEnvelope:
    """Runs whichever mode the request asks for and returns the shared envelope."""
    options = options or DeliberationOptions()
    framed = framed or frame_debate_request(request)
    mode = request.mode or "hybrid_council"
    if mode == "consensus":
        return await run_consensus(debate_id, request, framed, options.consensus)
    if mode == "advisory_panel":
        return await run_advisory_panel(debate_id, request, framed, options.advisory_panel)
    return to_run_envelope(await run_hybrid_council_debate(debate_id, request, framed, options.hybrid_council))


def to_run_envelope(run: DebateRun) -> RunEnvelope:
    """Views a flat `DebateRun` through the shared envelope, losslessly."""
    result = HybridCouncilResult(
        scouts=run.scouts,
        teams=run.teams,
        claims=run.claims,
        argument_nodes=run.argument_nodes,
        argument_edges=run.argument_edges,
        turns=run.turns,
        scorecard=run.scorecard,
        summary=run.summary,
        council_size=run.council_size,
    )
    return RunEnvelope(
        id=run.id,
        debate_id=run.debate_id,
        status=run.status,
        started_at=run.started_at,
        completed_at=run.completed_at,
        events=run.events,
        sources=run.sources,
        model_snapshots=run.model_snapshots,
        artifact_manifest=run.artifact_manifest,
        trace=run.trace,
        placeholders=run.placeholders,
        result=result,
    )


def to_debate_run(envelope: RunEnvelope) -> DebateRun:
    """The inverse of `to_run_envelope`, for callers still on the flat shape."""
    result = envelope.result
    if not isinstance(result, HybridCouncilResult):
        raise ValueError("Only hybrid_council runs have a flat DebateRun shape.")
    return DebateRun(
        id=envelope.id,
        debate_id=envelope.debate_id,
        status=envelope.status,
        started_at=envelope.started_at,
        completed_at=envelope.completed_at,
        council_size=result.council_size,
        events=envelope.events,
        scouts=result.scouts,
        teams=result.teams,
        sources=envelope.sources,
        claims=result.claims,
        argument_nodes=result.argument_nodes,
        argument_edges=result.argument_edges,
        turns=result.turns,
        scorecard=result.scorecard,
        summary=result.summary,
        model_snapshots=envelope.model_snapshots,
        artifact_manifest=envelope.artifact_manifest,
        trace=envelope.trace,
        placeholders=envelope.placeholders,
    )
