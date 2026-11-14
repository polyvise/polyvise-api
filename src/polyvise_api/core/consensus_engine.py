"""Consensus mode (`src/consensus/engine.ts`).

Independent agents answer, then revise across rounds after seeing each other.
Convergence is measured from their stances, never asked of a model.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .base import CamelModel, Opt, js_stringify
from .checkpoint import CheckpointSink, RunCheckpoint, RunCheckpointJournal
from .config import DebateRuntimeConfig, load_debate_runtime_config, model_roster_from_config
from .consensus_schema import ConsensusPanelOutput, ConsensusPositionOutput, ConsensusSummaryOutput
from .debate_engine import EventEmitter, EvidenceCollector, frame_debate_request
from .execution import (
    StageCopy,
    StepResult,
    average,
    build_framing_prompt,
    generate_structured,
    js_round,
    make_id,
    merge_model_snapshots,
    now,
    push_event,
    run_step,
)
from .llm import LlmProvider, create_default_llm_provider
from .search import collect_evidence_with_diagnostics
from .types import (
    CompleteEvent,
    ConsensusAgent,
    ConsensusAgentsEvent,
    ConsensusConvergence,
    ConsensusConvergenceEvent,
    ConsensusHoldout,
    ConsensusPosition,
    ConsensusResult,
    ConsensusRound,
    ConsensusRoundEvent,
    ConsensusStance,
    ConsensusSummary,
    ConsensusSummaryEvent,
    DebateEvent,
    DebateRequest,
    EvidenceSource,
    FramedDebate,
    FramedEvent,
    ModelSnapshot,
    ModelSnapshotEvent,
    PlaceholderInfo,
    RunArtifact,
    RunEnvelope,
    SourcesEvent,
    StageEvent,
    TraceStep,
)

DEFAULT_AGENT_COUNT = 5
DEFAULT_ROUNDS = 3
DEFAULT_CONVERGENCE_THRESHOLD = 0.25

#: Evenly spaced on 0..1 so a round's standard deviation reads directly as disagreement.
STANCE_VALUE: dict[str, float] = {
    "strongly_agree": 1,
    "agree": 0.75,
    "neutral": 0.5,
    "disagree": 0.25,
    "strongly_disagree": 0,
}

STAGE_COPY: StageCopy = {
    "queued": {
        "label": "Consensus run queued",
        "detail": "The subject was accepted and a consensus panel was initialized.",
    },
    "framing": {
        "label": "Panel assembled",
        "detail": "The question was framed and independent agents were given their lenses.",
    },
    "researching": {
        "label": "Evidence gathered",
        "detail": "Sources were collected, graded, and shared with every agent.",
    },
    "debating": {
        "label": "Agents answered and revised",
        "detail": "Each agent answered alone, then revised across rounds after seeing the others.",
    },
    "judging": {
        "label": "Convergence measured",
        "detail": "Stance spread was computed per round and the settled range was written up.",
    },
    "complete": {
        "label": "Consensus run complete",
        "detail": "The convergence curve, per-round positions, and dissent record are ready.",
    },
}

FALLBACK_LENSES = [
    ("Evidence reader", "What the strongest available data actually supports"),
    ("Systems thinker", "Second-order effects and how the parts interact over time"),
    ("Practitioner", "What implementing this would really cost and require"),
    ("Risk analyst", "Failure modes, worst cases, and who absorbs them"),
    ("Ethicist", "Who is affected, who decides, and whether that is fair"),
    ("Economist", "Incentives, tradeoffs, and opportunity cost"),
    ("Skeptic", "Where the case is weakest and what would falsify it"),
]


@dataclass
class ConsensusExecutionOptions:
    checkpoint: RunCheckpoint | None = None
    on_checkpoint: CheckpointSink | None = None
    provider: LlmProvider | None = None
    config: DebateRuntimeConfig | None = None
    emit: EventEmitter | None = None
    evidence: EvidenceCollector | None = None


def config_for_request(config: DebateRuntimeConfig, request: DebateRequest) -> DebateRuntimeConfig:
    models = request.models
    return config.with_(
        quick_model=((models and models.quick) or "").strip() or config.quick_model,
        deep_model=((models and models.deep) or "").strip() or config.deep_model,
        judge_model=((models and models.judge) or "").strip() or config.judge_model,
    )


class _PositionResult(CamelModel):
    position: ConsensusPosition
    snapshot: ModelSnapshot
    placeholder: PlaceholderInfo | None = Opt()


async def run_consensus(
    debate_id: str,
    request: DebateRequest,
    framed: FramedDebate | None = None,
    options: ConsensusExecutionOptions | None = None,
) -> RunEnvelope:
    options = options or ConsensusExecutionOptions()
    framed = framed or frame_debate_request(request)
    config = options.config or config_for_request(load_debate_runtime_config(), request)
    provider = options.provider or create_default_llm_provider(config)
    emit = options.emit or (lambda _event: None)
    collect = options.evidence or collect_evidence_with_diagnostics

    journal = RunCheckpointJournal(
        RunCheckpoint(
            debate_id=debate_id,
            run_id=make_id("run"),
            started_at=now(),
            input_key=js_stringify({"mode": "consensus", "request": request, "framed": framed}),
        ),
        options.checkpoint,
        options.on_checkpoint,
    )
    state = journal.state
    run_id, started_at, trace, snapshots, placeholders = (
        state.run_id,
        state.started_at,
        state.trace,
        state.snapshots,
        state.placeholders,
    )
    events: list[DebateEvent] = []

    def step(key: str, kind: TraceStep, execute: Callable[[], Awaitable[Any]], value_type: Any) -> Awaitable[Any]:
        return journal.run(key, lambda: run_step(trace, kind, execute), value_type)

    consensus = request.consensus
    agent_count = clamp(
        consensus.agent_count if consensus and consensus.agent_count is not None else DEFAULT_AGENT_COUNT, 3, 7
    )
    round_count = clamp(consensus.rounds if consensus and consensus.rounds is not None else DEFAULT_ROUNDS, 2, 5)
    threshold = clamp_float(
        consensus.convergence_threshold
        if consensus and consensus.convergence_threshold is not None
        else DEFAULT_CONVERGENCE_THRESHOLD,
        0,
        1,
    )

    def record_snapshot(snapshot: ModelSnapshot) -> None:
        for index, item in enumerate(snapshots):
            if item.id == snapshot.id:
                snapshots[index] = snapshot
                break
        else:
            snapshots.append(snapshot)
        emit(ModelSnapshotEvent(snapshot=snapshot))

    for snapshot in snapshots:
        emit(ModelSnapshotEvent(snapshot=snapshot))

    def stage(status: str) -> None:
        push_event(events, debate_id, run_id, status, STAGE_COPY)  # type: ignore[arg-type]
        emit(StageEvent(status=status))  # type: ignore[arg-type]

    stage("queued")

    async def frame_step() -> str:
        return f"Classified as {framed.topic_kind}."

    await step("frame", "frame", frame_step, type(None))
    emit(FramedEvent(resolution=framed.resolution, topic_kind=framed.topic_kind, high_stakes=framed.high_stakes))

    # ---------------------------------------------------------- panel build
    stage("framing")
    holder: dict[str, PlaceholderInfo | None] = {"agents": placeholders.scouts}

    async def panel_step() -> StepResult[list[ConsensusAgent]]:
        fallback = {"agents": [{"name": name, "lens": lens} for name, lens in FALLBACK_LENSES[:agent_count]]}
        result = await generate_structured(
            provider,
            "consensus panel builder",
            "consensusPanelOutput",
            fallback,
            ConsensusPanelOutput,
            config,
            build_framing_prompt(
                task=(
                    f"Create exactly {agent_count} agents who will answer this question independently. Each needs a "
                    "distinct analytical lens. Do NOT assign anyone a position to defend — they must be free to reach "
                    "any conclusion."
                ),
                subject=framed.subject,
                resolution=framed.resolution,
                context=framed.context,
                fallback=fallback,
            ),
            run_id,
        )
        record_snapshot(result.snapshot)
        holder["agents"] = result.placeholder
        built = [
            ConsensusAgent(
                id=make_id("agent"), name=agent.name, lens=agent.lens, model=provider.model_for_role("consensus agent")
            )
            for agent in result.data.agents[:agent_count]
        ]
        return StepResult(f"{len(built)} agents assembled with distinct lenses.", built)

    agents: list[ConsensusAgent] = await step("panel_builder", "panel_builder", panel_step, list[ConsensusAgent])
    if holder["agents"]:
        placeholders.scouts = holder["agents"]
    emit(ConsensusAgentsEvent(agents=agents, placeholder=holder["agents"]))

    # ------------------------------------------------------------- evidence
    stage("researching")

    async def evidence_step() -> StepResult[list[EvidenceSource]]:
        collected = await collect(framed.subject, framed.topic_kind, config)
        live = next((s.retrieved_via for s in collected.sources if s.retrieved_via != "mock"), None)
        return StepResult(
            f"Live {live} search evidence was attached."
            if live
            else f"Using deterministic development evidence. {collected.diagnostic or 'No live search provider returned sources.'}",
            collected.sources,
            "ok" if live else "warning",
        )

    sources: list[EvidenceSource] = await step("evidence", "evidence", evidence_step, list[EvidenceSource])
    emit(SourcesEvent(sources=sources))

    # --------------------------------------------------------------- rounds
    stage("debating")
    rounds: list[ConsensusRound] = []

    for round_number in range(1, round_count + 1):
        previous = rounds[-1] if rounds else None
        round_holder: dict[str, PlaceholderInfo | None] = {"value": placeholders.turn(round_key(round_number))}

        async def round_step(
            round_number: int = round_number,
            previous: ConsensusRound | None = previous,
            round_holder: dict[str, PlaceholderInfo | None] = round_holder,
        ) -> StepResult[list[ConsensusPosition]]:
            collected: list[ConsensusPosition] = []
            # One call per agent: round 1 must be independent, and one agent's
            # failure cannot take the rest of the panel down with it.
            for agent in agents:
                prior = next((p for p in previous.positions if p.agent_id == agent.id), None) if previous else None
                fallback = {
                    "positions": [
                        {
                            "agentId": agent.id,
                            "agentName": agent.name,
                            "stance": prior.stance if prior else "neutral",
                            "answer": prior.answer if prior else f"Unresolved from the {agent.lens.lower()} view.",
                            "rationale": prior.rationale
                            if prior
                            else f"No model output was available for the {agent.lens.lower()} lens.",
                            "confidence": prior.confidence if prior else 0.3,
                            "sourceIds": prior.source_ids if prior else [],
                        }
                    ]
                }

                async def generate(
                    agent: ConsensusAgent = agent, prior: ConsensusPosition | None = prior, fallback: dict = fallback
                ) -> _PositionResult:
                    result = await generate_structured(
                        provider,
                        f"consensus agent {agent.lens}",
                        "consensusPositionOutput",
                        fallback,
                        ConsensusPositionOutput,
                        config,
                        build_round_prompt(framed, sources, agent, round_number, previous, fallback),
                        run_id,
                    )
                    raw = result.data.positions[0]
                    position = ConsensusPosition(
                        id=make_id("position"),
                        agent_id=agent.id,
                        agent_name=agent.name,
                        round=round_number,
                        stance=raw.stance,
                        answer=raw.answer,
                        rationale=raw.rationale,
                        confidence=raw.confidence,
                        # Derived, not taken on the model's word.
                        changed_from_previous=prior.stance != raw.stance if prior else False,
                        source_ids=raw.source_ids,
                        model=None if result.placeholder else result.snapshot.model,
                    )
                    return _PositionResult(position=position, snapshot=result.snapshot, placeholder=result.placeholder)

                completed = await journal.run(f"position:{round_number}:{agent.id}", generate, _PositionResult)
                record_snapshot(
                    completed.snapshot.model_copy(update={"id": f"{completed.snapshot.id}-round-{round_number}"})
                )
                round_holder["value"] = round_holder["value"] or completed.placeholder
                collected.append(completed.position)

            moved = sum(1 for p in collected if p.changed_from_previous)
            return StepResult(
                f"{len(collected)} agents answered independently."
                if round_number == 1
                else f"{moved} of {len(collected)} agents moved in round {round_number}.",
                collected,
            )

        positions: list[ConsensusPosition] = await step(
            f"round:{round_number}", "answer" if round_number == 1 else "revise", round_step, list[ConsensusPosition]
        )
        current = ConsensusRound(round=round_number, positions=positions, spread=spread_of(positions))
        rounds.append(current)
        if round_holder["value"]:
            placeholders.set_turn(round_key(round_number), round_holder["value"])
        emit(ConsensusRoundEvent(round=current, placeholder=round_holder["value"]))

    # ---------------------------------------------------- convergence + write
    stage("judging")
    final_round = rounds[-1]
    modal = modal_stance(final_round.positions)
    dissenters = [p for p in final_round.positions if p.stance != modal]
    holder["summary"] = placeholders.summary

    async def converge_step() -> StepResult[ConsensusSummaryOutput]:
        fallback = {
            "headline": f"The panel settled {'into agreement' if final_round.spread <= threshold else 'without converging'}.",
            "finding": f"After {len(rounds)} rounds the panel's stance spread was {final_round.spread:.2f}.",
            "finalAnswer": "Summary unavailable. Review the individual positions for the panel’s answers.",
            "range": describe_range(final_round.positions),
            "agreed": [],
            "contested": [],
            "unresolvedUncertainties": [],
            "holdoutReasons": [
                {
                    "agentId": p.agent_id,
                    "reason": f"Held a {readable_stance(p.stance)} position while the panel settled on {readable_stance(modal)}.",
                }
                for p in dissenters
            ],
            "confidence": js_round((1 - final_round.spread) * 100),
            "highStakesDisclaimer": framed.high_stakes.message if framed.high_stakes else None,
        }
        result = await generate_structured(
            provider,
            "consensus summary",
            "consensusSummaryOutput",
            fallback,
            ConsensusSummaryOutput,
            config,
            build_summary_prompt(framed, sources, rounds, modal, dissenters, threshold, fallback),
            run_id,
        )
        record_snapshot(result.snapshot)
        holder["summary"] = result.placeholder
        return StepResult(f"Consensus written up over {len(rounds)} rounds.", result.data)

    written: ConsensusSummaryOutput = await step("converge", "converge", converge_step, ConsensusSummaryOutput)
    if holder["summary"]:
        placeholders.summary = holder["summary"]

    convergence = ConsensusConvergence(
        converged=final_round.spread <= threshold,
        final_answer=written.final_answer,
        agreement_level=round2(1 - final_round.spread),
        range=written.range,
        spread_by_round=[entry.spread for entry in rounds],
    )
    emit(ConsensusConvergenceEvent(convergence=convergence))

    # Reasons come from the model, but membership does not: an entry for an
    # agent that actually agreed is dropped rather than reported as dissent.
    reason_for = {entry.agent_id: entry.reason for entry in written.holdout_reasons}
    holdouts = [
        ConsensusHoldout(
            agent_id=p.agent_id,
            agent_name=p.agent_name,
            stance=p.stance,
            position=p.answer,
            reason=reason_for.get(p.agent_id)
            or f"Held a {readable_stance(p.stance)} position while the panel settled on {readable_stance(modal)}.",
        )
        for p in dissenters
    ]

    summary = ConsensusSummary(
        headline=written.headline,
        finding=written.finding,
        agreed=written.agreed,
        contested=written.contested,
        unresolved_uncertainties=written.unresolved_uncertainties,
        confidence=written.confidence
        if written.confidence is not None
        else js_round(convergence.agreement_level * 100),
        high_stakes_disclaimer=written.high_stakes_disclaimer or None,
    )
    emit(ConsensusSummaryEvent(summary=summary, holdouts=holdouts, placeholder=holder["summary"]))

    stage("complete")
    emit(CompleteEvent(run_id=run_id))

    model_snapshots = merge_model_snapshots(model_roster_from_config(config), snapshots)
    result = ConsensusResult(agents=agents, rounds=rounds, convergence=convergence, holdouts=holdouts, summary=summary)

    async def persist_step() -> str:
        return "Consensus run assembled for repository persistence."

    await run_step(trace, "persist", persist_step)

    return RunEnvelope(
        id=run_id,
        debate_id=debate_id,
        status="complete",
        started_at=started_at,
        completed_at=now(),
        events=events,
        sources=sources,
        model_snapshots=model_snapshots,
        artifact_manifest=build_artifact_manifest(agents, rounds, sources, model_snapshots),
        trace=list(trace),
        placeholders=placeholders.model_copy(deep=True),
        result=result,
    )


def build_round_prompt(
    framed: FramedDebate,
    sources: list[EvidenceSource],
    agent: ConsensusAgent,
    round_number: int,
    previous: ConsensusRound | None,
    fallback: Any,
) -> str:
    if round_number == 1:
        task = (
            f'You are "{agent.name}". Your lens: {agent.lens}. Answer the resolution independently. You have not seen '
            "anyone else's answer and must not guess at one. Reach whatever conclusion the evidence and your lens "
            'support — agreeing with an imagined majority is a failure. Set "stance" to your honest position on the resolution.'
        )
    else:
        task = (
            f'You are "{agent.name}". Your lens: {agent.lens}. You have now seen the other agents\' answers from round '
            f"{round_number - 1}. Revise your position ONLY if their reasoning actually changed your mind. Holding your "
            "position against the majority is a legitimate outcome and is preferred over drifting toward agreement for "
            'its own sake. Set "stance" to your position after considering theirs.'
        )
    lines = [
        build_framing_prompt(
            task=task,
            subject=framed.subject,
            resolution=framed.resolution,
            context=framed.context,
            sources=sources,
            fallback=fallback,
        )
    ]
    if previous:
        own = next((p for p in previous.positions if p.agent_id == agent.id), None)
        if own:
            lines.extend(
                [
                    "",
                    f"YOUR PREVIOUS POSITION (round {previous.round}): [{own.stance}] {own.answer}",
                    f"YOUR PREVIOUS REASONING: {own.rationale}",
                ]
            )
        others = [p for p in previous.positions if p.agent_id != agent.id]
        if others:
            lines.extend(["", f"OTHER AGENTS IN ROUND {previous.round}:"])
            for p in others:
                lines.append(f"- {p.agent_name} [{p.stance}]: {p.answer} — {p.rationale}")
    lines.extend(["", 'Return exactly one entry in "positions", for yourself only.'])
    return "\n".join(lines)


def build_summary_prompt(
    framed: FramedDebate,
    sources: list[EvidenceSource],
    rounds: list[ConsensusRound],
    modal: str,
    dissenters: list[ConsensusPosition],
    threshold: float,
    fallback: Any,
) -> str:
    final_round = rounds[-1]
    lines = [
        build_framing_prompt(
            task=(
                "Write up what this panel actually concluded. Report the range of positions honestly — if the panel did "
                'not converge, say so plainly rather than manufacturing a consensus. "finalAnswer" must reflect the '
                'majority position, and "range" must describe the spread including any dissent. Do not describe '
                "dissenting agents as mistaken."
            ),
            subject=framed.subject,
            resolution=framed.resolution,
            context=framed.context,
            sources=sources,
            fallback=fallback,
        ),
        "",
        f"ROUNDS RUN: {len(rounds)}",
        f"STANCE SPREAD BY ROUND (0 = total agreement): {', '.join(f'{r.spread:.2f}' for r in rounds)}",
        f"CONVERGENCE THRESHOLD: {threshold:.2f} — the panel {'DID' if final_round.spread <= threshold else 'DID NOT'} converge.",
        f"MAJORITY STANCE: {modal}",
        "",
        "FINAL POSITIONS:",
    ]
    for p in final_round.positions:
        lines.append(f"- {p.agent_name} [{p.stance}]: {p.answer} — {p.rationale}")
    if dissenters:
        lines.extend(
            [
                "",
                f"DISSENTERS (still outside the majority): {', '.join(p.agent_name for p in dissenters)}.",
                'Give a reason for each in "holdoutReasons", keyed by agentId.',
            ]
        )
    else:
        lines.extend(["", 'No agent dissented. Return an empty "holdoutReasons".'])
    return "\n".join(lines)


def _stance(item: Any) -> str:
    return item["stance"] if isinstance(item, dict) else item.stance


def spread_of(positions: list[Any]) -> float:
    """Disagreement across a round, 0..1: the doubled standard deviation of stance values."""
    if len(positions) < 2:
        return 0
    values = [STANCE_VALUE[_stance(p)] for p in positions]
    mean = average(values)
    variance = average([(value - mean) ** 2 for value in values])
    return round2(min(1, math.sqrt(variance) * 2))


def modal_stance(positions: list[Any]) -> ConsensusStance:
    """The most common stance. Ties break toward the stance nearest the panel mean."""
    counts: dict[str, int] = {}
    for p in positions:
        counts[_stance(p)] = counts.get(_stance(p), 0) + 1
    mean = average([STANCE_VALUE[_stance(p)] for p in positions])
    best = "neutral"
    best_count = -1
    for stance, count in counts.items():
        if count > best_count:
            best, best_count = stance, count
            continue
        if count == best_count and abs(STANCE_VALUE[stance] - mean) < abs(STANCE_VALUE[best] - mean):
            best = stance
    return best  # type: ignore[return-value]


def describe_range(positions: list[ConsensusPosition]) -> str:
    unique = list(dict.fromkeys(p.stance for p in positions))
    if len(unique) == 1:
        return f"All {len(positions)} agents landed on {readable_stance(unique[0])}."
    ordered = sorted(positions, key=lambda p: STANCE_VALUE[p.stance], reverse=True)
    return f"Positions ran from {readable_stance(ordered[0].stance)} to {readable_stance(ordered[-1].stance)}."


def readable_stance(stance: str) -> str:
    return stance.replace("_", " ")


def round_key(round_number: int) -> str:
    """Maps numbered consensus rounds onto the debate round names `RunPlaceholders.turns` uses."""
    keys = ["opening", "cross_examination", "rebuttal", "closing", "judge_review"]
    return keys[min(round_number - 1, len(keys) - 1)]


def build_artifact_manifest(
    agents: list[ConsensusAgent],
    rounds: list[ConsensusRound],
    sources: list[EvidenceSource],
    model_snapshots: list[ModelSnapshot],
) -> list[RunArtifact]:
    created_at = now()
    position_count = sum(len(r.positions) for r in rounds)

    def artifact(kind: str, label: str, count: int) -> RunArtifact:
        return RunArtifact(id=make_id("artifact"), kind=kind, label=label, record_count=count, created_at=created_at)  # type: ignore[arg-type]

    return [
        artifact("run_state", "Consensus run state", 1),
        artifact("lenses", "Panel agents", len(agents)),
        artifact("evidence", "Source ledger", len(sources)),
        artifact("positions", "Round positions", position_count),
        artifact("convergence", "Convergence curve", len(rounds)),
        artifact("summary", "Consensus write-up", 1),
        artifact("models", "Model snapshots", len(model_snapshots)),
    ]


def clamp(value: float, low: int, high: int) -> int:
    return min(high, max(low, js_round(value)))


def clamp_float(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def round2(value: float) -> float:
    return js_round(value * 100) / 100
