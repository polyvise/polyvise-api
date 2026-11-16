"""Advisory panel mode (`src/panel/engine.ts`).

Fixed lenses advise independently; a chair maps where they agree and where
they genuinely conflict.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .base import CamelModel, Opt, js_stringify
from .checkpoint import CheckpointSink, RunCheckpoint, RunCheckpointJournal
from .config import DebateRuntimeConfig, load_debate_runtime_config, model_roster_from_config
from .debate_engine import EventEmitter, EvidenceCollector, frame_debate_request
from .execution import (
    StageCopy,
    StepResult,
    build_framing_prompt,
    generate_structured,
    make_id,
    merge_model_snapshots,
    now,
    push_event,
    run_step,
)
from .llm import LlmProvider, create_default_llm_provider
from .panel_schema import PanelAdviceOutput, PanelChairOutput
from .search import collect_evidence_with_diagnostics
from .types import (
    PANEL_LENS_IDS,
    AdvisoryPanelResult,
    CompleteEvent,
    DebateEvent,
    DebateRequest,
    EvidenceSource,
    FramedDebate,
    FramedEvent,
    ModelSnapshot,
    ModelSnapshotEvent,
    PanelAdvice,
    PanelAdviceEvent,
    PanelAgreement,
    PanelChairEvent,
    PanelChairSynthesis,
    PanelConflict,
    PanelConflictPosition,
    PanelLens,
    PanelLensesEvent,
    PanelLensId,
    PlaceholderInfo,
    RunArtifact,
    RunEnvelope,
    SourcesEvent,
    StageEvent,
    TraceStep,
)

STAGE_COPY: StageCopy = {
    "queued": {
        "label": "Advisory panel queued",
        "detail": "The subject was accepted and an advisory panel was initialized.",
    },
    "framing": {"label": "Panel seated", "detail": "The question was framed and each lens was given its brief."},
    "researching": {
        "label": "Evidence gathered",
        "detail": "Sources were collected, graded, and shared with every lens.",
    },
    "debating": {
        "label": "Lenses advised",
        "detail": "Each lens gave its advice separately, without seeing the others.",
    },
    "judging": {
        "label": "Chair synthesized",
        "detail": "The chair mapped where the panel agrees and where it genuinely conflicts.",
    },
    "complete": {
        "label": "Advisory panel complete",
        "detail": "The per-lens advice, agreement map, and conflict record are ready.",
    },
}

#: Fixed rather than model-authored, so two runs apply the same viewpoints and can be compared.
LENS_BRIEFS: dict[str, dict[str, str]] = {
    "economist": {
        "name": "Economist",
        "brief": "Costs, incentives, tradeoffs, and what is given up by choosing this",
        "role": "panel economist",
    },
    "ethicist": {
        "name": "Ethicist",
        "brief": "Who is affected, who decides, and whether the distribution is defensible",
        "role": "panel ethicist",
    },
    "operator": {
        "name": "Operator",
        "brief": "What execution actually takes: sequencing, staffing, failure modes in practice",
        "role": "panel operator",
    },
    "skeptic": {
        "name": "Skeptic",
        "brief": "Where the case is weakest, what is being assumed, and what would falsify it",
        "role": "panel skeptic",
    },
}


@dataclass
class AdvisoryPanelExecutionOptions:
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


class _AdviceResult(CamelModel):
    entry: PanelAdvice
    placeholder: PlaceholderInfo | None = Opt()


async def run_advisory_panel(
    debate_id: str,
    request: DebateRequest,
    framed: FramedDebate | None = None,
    options: AdvisoryPanelExecutionOptions | None = None,
) -> RunEnvelope:
    options = options or AdvisoryPanelExecutionOptions()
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
            input_key=js_stringify({"mode": "advisory_panel", "request": request, "framed": framed}),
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

    selected = dedupe_lenses(
        list(request.panel.lenses) if request.panel and request.panel.lenses else list(PANEL_LENS_IDS)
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

    # ------------------------------------------------------------ seat panel
    stage("framing")

    async def seat_step() -> StepResult[list[PanelLens]]:
        seated = [
            PanelLens(
                id=lens_id,
                name=LENS_BRIEFS[lens_id]["name"],
                brief=LENS_BRIEFS[lens_id]["brief"],
                model=provider.model_for_role(LENS_BRIEFS[lens_id]["role"]),
            )
            for lens_id in selected
        ]
        return StepResult(f"{len(seated)} lenses seated.", seated)

    lenses: list[PanelLens] = await step("panel_builder", "panel_builder", seat_step, list[PanelLens])
    emit(PanelLensesEvent(lenses=lenses))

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

    # --------------------------------------------------------------- advice
    stage("debating")
    advice: list[PanelAdvice] = []
    advice_placeholder: PlaceholderInfo | None = None

    # One call per lens, each blind to the others, so the chair measures
    # independent convergence rather than echo. Because no lens reads another,
    # they run concurrently; each advice event is emitted as its lens finishes.
    async def advise(lens: PanelLens) -> _AdviceResult:
        async def advise_step() -> StepResult[_AdviceResult]:
            fallback = {
                "recommendation": f"No advice was produced from the {lens.name.lower()} lens.",
                "reasoning": f"The {lens.name.lower()} lens did not return usable output for this question.",
                "keyRisks": [],
                "conditions": [],
                "confidence": 0.3,
                "sourceIds": [],
            }
            result = await generate_structured(
                provider,
                LENS_BRIEFS[lens.id]["role"],
                "panelAdviceOutput",
                fallback,
                PanelAdviceOutput,
                config,
                build_framing_prompt(
                    task=(
                        f"You are the {lens.name} on an advisory panel. Your remit: {lens.brief}. Advise on the "
                        "resolution from that vantage point only — do not try to cover the whole question or to balance "
                        "other perspectives, because other advisors hold them. You have not seen their advice. State "
                        "plainly what you would do and what would have to be true for you to endorse it. Cite evidence "
                        "by id where it bears on your reasoning."
                    ),
                    subject=framed.subject,
                    resolution=framed.resolution,
                    context=framed.context,
                    sources=sources,
                    fallback=fallback,
                ),
                run_id,
            )
            record_snapshot(result.snapshot)
            data = result.data
            entry = PanelAdvice(
                id=make_id("advice"),
                lens_id=lens.id,
                lens_name=lens.name,
                recommendation=data.recommendation,
                reasoning=data.reasoning,
                key_risks=data.key_risks,
                conditions=data.conditions,
                confidence=data.confidence,
                source_ids=data.source_ids,
                model=None if result.placeholder else result.snapshot.model,
            )
            return StepResult(f"{lens.name} advised.", _AdviceResult(entry=entry, placeholder=result.placeholder))

        given: _AdviceResult = await step(f"advice:{lens.id}", "advise", advise_step, _AdviceResult)
        emit(PanelAdviceEvent(advice=given.entry, placeholder=given.placeholder))
        return given

    # Let every lens settle before surfacing a failure, so a resumed run
    # replays the lenses that did finish instead of paying for them again.
    outcomes = await asyncio.gather(*(advise(lens) for lens in lenses), return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome
    for given in outcomes:
        advice_placeholder = advice_placeholder or given.placeholder
        advice.append(given.entry)
    if advice_placeholder:
        placeholders.claims = advice_placeholder

    # ---------------------------------------------------------------- chair
    stage("judging")
    holder: dict[str, PlaceholderInfo | None] = {"chair": placeholders.summary}

    async def chair_step() -> StepResult[PanelChairOutput]:
        fallback = {
            "headline": "The panel advised without a chair synthesis.",
            "throughLine": f"{len(advice)} lenses advised on the resolution.",
            "agreements": [],
            "conflicts": [],
            "decisionGuidance": "Read each lens's advice directly; no synthesis was produced.",
            "confidence": 30,
            "highStakesDisclaimer": framed.high_stakes.message if framed.high_stakes else None,
        }
        result = await generate_structured(
            provider,
            "panel chair",
            "panelChairOutput",
            fallback,
            PanelChairOutput,
            config,
            build_chair_prompt(framed, sources, advice, fallback),
            run_id,
        )
        record_snapshot(result.snapshot)
        holder["chair"] = result.placeholder
        return StepResult(
            f"Chair mapped {len(result.data.agreements)} agreements and {len(result.data.conflicts)} conflicts.",
            result.data,
        )

    chair: PanelChairOutput = await step("chair", "chair", chair_step, PanelChairOutput)
    if holder["chair"]:
        placeholders.summary = holder["chair"]

    seated_ids = {lens.id for lens in lenses}
    # A chair that attributes a view to a lens which never sat on this panel
    # has invented it, so those attributions are dropped rather than shown.
    agreements = [
        PanelAgreement(point=a.point, lens_ids=[i for i in a.lens_ids if i in seated_ids]) for a in chair.agreements
    ]
    conflicts = [
        PanelConflict(
            point=c.point,
            positions=[
                PanelConflictPosition(lens_id=p.lens_id, stance=p.stance)
                for p in c.positions
                if p.lens_id in seated_ids
            ],
        )
        for c in chair.conflicts
    ]
    synthesis = PanelChairSynthesis(
        headline=chair.headline,
        through_line=chair.through_line,
        agreements=[a for a in agreements if len(a.lens_ids) >= 2],
        conflicts=[c for c in conflicts if len(c.positions) >= 2],
        decision_guidance=chair.decision_guidance,
        confidence=chair.confidence if chair.confidence is not None else 50,
        high_stakes_disclaimer=chair.high_stakes_disclaimer or None,
    )
    emit(PanelChairEvent(chair=synthesis, placeholder=holder["chair"]))

    stage("complete")
    emit(CompleteEvent(run_id=run_id))

    model_snapshots = merge_model_snapshots(model_roster_from_config(config), snapshots)
    result = AdvisoryPanelResult(lenses=lenses, advice=advice, chair=synthesis)

    async def persist_step() -> str:
        return "Advisory panel run assembled for repository persistence."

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
        artifact_manifest=build_artifact_manifest(lenses, advice, sources, model_snapshots),
        trace=list(trace),
        placeholders=placeholders.model_copy(deep=True),
        result=result,
    )


def build_chair_prompt(
    framed: FramedDebate, sources: list[EvidenceSource], advice: list[PanelAdvice], fallback: Any
) -> str:
    lines = [
        build_framing_prompt(
            task=(
                "You chaired this advisory panel. Map where the advisors actually agree and where they genuinely "
                "conflict. Do not resolve a conflict by picking a winner and do not soften one into agreement — an "
                "unresolved disagreement between advisors is the most useful thing you can report. Only list an "
                "agreement when at least two named advisors made that point. Attribute every position to the advisor "
                "who actually made it."
            ),
            subject=framed.subject,
            resolution=framed.resolution,
            context=framed.context,
            sources=sources,
            fallback=fallback,
        ),
        "",
        f"ADVISORS ON THIS PANEL: {', '.join(f'{e.lens_name} ({e.lens_id})' for e in advice)}.",
        "Use only these lensIds.",
        "",
        "ADVICE RECEIVED:",
    ]
    for entry in advice:
        lines.extend(
            [
                "",
                f"--- {entry.lens_name} ({entry.lens_id}), confidence {entry.confidence:.2f}",
                f"RECOMMENDS: {entry.recommendation}",
                f"REASONING: {entry.reasoning}",
            ]
        )
        if entry.key_risks:
            lines.append(f"RISKS: {'; '.join(entry.key_risks)}")
        if entry.conditions:
            lines.append(f"CONDITIONS: {'; '.join(entry.conditions)}")
    return "\n".join(lines)


def dedupe_lenses(requested: list[PanelLensId]) -> list[PanelLensId]:
    """Preserves caller order, drops repeats, and never seats an empty panel."""
    ordered = list(dict.fromkeys(requested))
    return ordered or list(PANEL_LENS_IDS)


def build_artifact_manifest(
    lenses: list[PanelLens],
    advice: list[PanelAdvice],
    sources: list[EvidenceSource],
    model_snapshots: list[ModelSnapshot],
) -> list[RunArtifact]:
    created_at = now()

    def artifact(kind: str, label: str, count: int) -> RunArtifact:
        return RunArtifact(id=make_id("artifact"), kind=kind, label=label, record_count=count, created_at=created_at)  # type: ignore[arg-type]

    return [
        artifact("run_state", "Advisory panel run state", 1),
        artifact("lenses", "Panel lenses", len(lenses)),
        artifact("evidence", "Source ledger", len(sources)),
        artifact("advice", "Per-lens advice", len(advice)),
        artifact("synthesis", "Chair synthesis", 1),
        artifact("models", "Model snapshots", len(model_snapshots)),
    ]
