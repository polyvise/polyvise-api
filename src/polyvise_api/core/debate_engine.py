"""The Hybrid Council workflow executor (`src/debate/engine.ts`).

frame -> scout -> team_builder -> evidence -> opening -> cross_exam
      -> rebuttal -> closing -> judge_review -> scorecard -> summary -> persist
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .base import CamelModel, Opt, js_stringify
from .checkpoint import CheckpointSink, RunCheckpoint, RunCheckpointJournal
from .config import DebateRuntimeConfig, load_debate_runtime_config, model_roster_from_config
from .execution import (
    StepResult,
    average,
    generate_structured,
    js_round,
    make_id,
    merge_model_snapshots,
    now,
    push_event,
    run_step,
)
from .llm import LlmProvider, create_default_llm_provider
from .schema import (
    ClaimOutput,
    DebateTurnOutput,
    DebateTurnOutputItem,
    FinalSummaryOutput,
    JudgeScorecardOutput,
    ScoutOutput,
)
from .search import EvidenceCollectionResult, collect_evidence_with_diagnostics
from .topic import classify_topic, detect_high_stakes, frame_resolution
from .types import (
    ArgumentEdge,
    ArgumentMapEvent,
    ArgumentNode,
    Claim,
    ClaimsEvent,
    CompleteEvent,
    CouncilSize,
    DebateAgent,
    DebateEvent,
    DebateJudge,
    DebateRequest,
    DebateRound,
    DebateRun,
    DebateSummary,
    DebateTeam,
    EvidenceSource,
    FramedDebate,
    FramedEvent,
    ModelSnapshot,
    ModelSnapshotEvent,
    PlaceholderInfo,
    ProductNote,
    RoundTurn,
    RunArtifact,
    Scorecard,
    ScorecardEvent,
    ScoreCategory,
    ScoutsEvent,
    SourcesEvent,
    StageEvent,
    StanceScout,
    SummaryEvent,
    TeamsEvent,
    TraceStep,
    TurnsEvent,
)

A = re.ASCII
EventEmitter = Callable[[Any], None]
EvidenceCollector = Callable[[str, str, DebateRuntimeConfig], Awaitable[EvidenceCollectionResult]]

STAGE_COPY = {
    "queued": {
        "label": "Debate queued",
        "detail": "The subject was accepted and the Hybrid Council run was initialized.",
    },
    "framing": {
        "label": "Resolution framed",
        "detail": "The free-text subject was converted into a neutral debate resolution.",
    },
    "researching": {
        "label": "Evidence gathered",
        "detail": "Sources were collected, deduplicated, and attached to claim-level arguments.",
    },
    "debating": {
        "label": "Agents debated",
        "detail": "Pro and con agents completed opening, cross-examination, rebuttal, and closing rounds.",
    },
    "judging": {
        "label": "Judge synthesized",
        "detail": "The neutral judge scored tradeoffs and prepared the decision brief.",
    },
    "complete": {
        "label": "Debate complete",
        "detail": "The decision brief, argument map, source ledger, and transcript are ready.",
    },
}

ROUND_ORDER: list[DebateRound] = ["opening", "cross_examination", "rebuttal", "closing", "judge_review"]


def frame_debate_request(request: DebateRequest) -> FramedDebate:
    """The framed question every mode starts from."""
    topic_kind = classify_topic(request.subject, request.context)
    subject = request.subject.strip()
    if request.mode and request.mode != "hybrid_council":
        resolution = re.sub(r"\s+", " ", re.sub(r"^resolved:\s*", "", subject, flags=re.I))
    else:
        resolution = frame_resolution(subject, topic_kind)
    return FramedDebate(
        subject=subject,
        context=(request.context or "").strip() or None,
        resolution=resolution,
        topic_kind=topic_kind,
        high_stakes=detect_high_stakes(request.subject, request.context),
    )


@dataclass
class DebateExecutionOptions:
    provider: LlmProvider | None = None
    config: DebateRuntimeConfig | None = None
    emit: EventEmitter | None = None
    #: Emit each validated speaker batch as it completes, instead of waiting for
    #: the whole round. Events are append-only and share IDs with the final run.
    stream_turns: bool = False
    #: Resume a private checkpoint from a previous attempt of this same debate.
    checkpoint: RunCheckpoint | None = None
    #: Awaited after each completed operation and on failure, before proceeding.
    on_checkpoint: CheckpointSink | None = None
    #: Replaces evidence collection (tests, or an app-supplied evidence source).
    evidence: EvidenceCollector | None = None


def config_for_request(config: DebateRuntimeConfig, request: DebateRequest) -> DebateRuntimeConfig:
    models = request.models

    def slot(value: str | None) -> str:
        return (value or "").strip()

    return config.with_(
        quick_model=slot(models and models.quick) or config.quick_model,
        deep_model=slot(models and models.deep) or config.deep_model,
        yes_model=slot(models and models.yes) or slot(models and models.quick) or config.yes_model,
        no_model=slot(models and models.no) or slot(models and models.deep) or config.no_model,
        judge_model=slot(models and models.judge) or config.judge_model,
    )


async def run_hybrid_council_debate(
    debate_id: str,
    request: DebateRequest,
    framed: FramedDebate | None = None,
    options: DebateExecutionOptions | None = None,
) -> DebateRun:
    options = options or DebateExecutionOptions()
    framed = framed or frame_debate_request(request)
    config = options.config or config_for_request(load_debate_runtime_config(), request)
    return await _DebateWorkflowExecutor(options, config).run(debate_id, request, framed)


class _ClaimBatch(CamelModel):
    data: ClaimOutput
    snapshot: ModelSnapshot
    placeholder: PlaceholderInfo | None = Opt()


class _TurnBatch(CamelModel):
    snapshot: ModelSnapshot
    placeholder: PlaceholderInfo | None = Opt()
    completed_turns: list[RoundTurn]


class _DebateWorkflowExecutor:
    def __init__(self, options: DebateExecutionOptions, config: DebateRuntimeConfig):
        self.options = options
        self.config = config
        self.provider = options.provider or create_default_llm_provider(config)
        self.emit = options.emit or (lambda _event: None)
        self.stream_turns = options.stream_turns
        self.collect = options.evidence or collect_evidence_with_diagnostics

    async def run(self, debate_id: str, request: DebateRequest, framed: FramedDebate) -> DebateRun:
        config = self.config
        journal = RunCheckpointJournal(
            RunCheckpoint(
                debate_id=debate_id,
                run_id=make_id("run"),
                started_at=now(),
                input_key=js_stringify({"request": request, "framed": framed, "maxRounds": config.max_rounds}),
            ),
            self.options.checkpoint,
            self.options.on_checkpoint,
        )
        state = journal.state
        run_id, started_at = state.run_id, state.started_at
        events: list[DebateEvent] = []
        trace = state.trace
        snapshots = state.snapshots
        # Mirrors the per-step `placeholder` on the event stream so a consumer
        # reading the stored run can tell filler from model output.
        placeholders = state.placeholders
        council_size: CouncilSize = request.council_size or "quartet"

        def record_snapshot(snapshot: ModelSnapshot) -> None:
            for index, item in enumerate(snapshots):
                if item.id == snapshot.id:
                    snapshots[index] = snapshot
                    break
            else:
                snapshots.append(snapshot)
            self.emit(ModelSnapshotEvent(snapshot=snapshot))

        for snapshot in snapshots:
            self.emit(ModelSnapshotEvent(snapshot=snapshot))

        def step(key: str, kind: TraceStep, execute: Callable[[], Awaitable[Any]], value_type: Any) -> Awaitable[Any]:
            return journal.run(key, lambda: run_step(trace, kind, execute), value_type)

        def stage(status: str) -> None:
            push_event(events, debate_id, run_id, status, STAGE_COPY)  # type: ignore[arg-type]
            self.emit(StageEvent(status=status))  # type: ignore[arg-type]

        stage("queued")

        async def frame_step() -> str:
            return f"Classified as {framed.topic_kind}."

        await step("frame", "frame", frame_step, type(None))
        self.emit(
            FramedEvent(resolution=framed.resolution, topic_kind=framed.topic_kind, high_stakes=framed.high_stakes)
        )

        # ----------------------------------------------------------- scouts
        stage("framing")
        holder: dict[str, PlaceholderInfo | None] = {"scouts": placeholders.scouts}

        async def scouts_step() -> StepResult[list[StanceScout]]:
            fallback_scouts = build_stance_scouts(framed, config)
            if council_size == "duo":
                return StepResult("Used deterministic duo scouts to avoid a startup LLM call.", fallback_scouts)
            fallback = {"scouts": [scout.dump() for scout in fallback_scouts]}
            result = await generate_structured(
                self.provider,
                "stance scout",
                "scoutOutput",
                fallback,
                ScoutOutput,
                config,
                build_generation_prompt(
                    task="Create five debate agents with distinct lenses for this exact resolution.",
                    framed=framed,
                    fallback=fallback,
                ),
                run_id,
            )
            record_snapshot(result.snapshot)
            holder["scouts"] = result.placeholder
            scouts = [StanceScout(id=make_id("scout"), **scout.model_dump()) for scout in result.data.scouts]
            return StepResult(f"{len(result.data.scouts)} stance scouts generated independent lenses.", scouts)

        scouts: list[StanceScout] = await step("scouts", "scout", scouts_step, list[StanceScout])
        if holder["scouts"]:
            placeholders.scouts = holder["scouts"]
        self.emit(ScoutsEvent(scouts=scouts, placeholder=holder["scouts"]))

        async def teams_step() -> StepResult[DebateTeam]:
            built = build_debate_teams(scouts, council_size)
            return StepResult(
                "Selected one pro and one con agent plus a neutral judge."
                if council_size == "duo"
                else "Selected two pro and two con agents plus a neutral judge.",
                built,
            )

        teams: DebateTeam = await step("teams", "team_builder", teams_step, DebateTeam)
        self.emit(TeamsEvent(teams=teams))

        # --------------------------------------------------------- evidence
        stage("researching")

        async def evidence_step() -> StepResult[list[EvidenceSource]]:
            collected = await self.collect(framed.subject, framed.topic_kind, config)
            live = next((source.retrieved_via for source in collected.sources if source.retrieved_via != "mock"), None)
            return StepResult(
                f"Live {live} search evidence was attached."
                if live
                else f"Using deterministic development evidence. {collected.diagnostic or 'No live search provider returned sources.'}",
                collected.sources,
                "ok" if live else "warning",
            )

        sources: list[EvidenceSource] = await step("evidence", "evidence", evidence_step, list[EvidenceSource])
        self.emit(SourcesEvent(sources=sources))

        # ----------------------------------------------------------- claims
        holder["claims"] = placeholders.claims

        async def claims_step() -> StepResult[list[Claim]]:
            fallback_claims = [claim.dump() for claim in build_claims(framed, sources)]
            generated = []
            batches = (
                [("pro", "pro advocate claim builder"), ("con", "con advocate claim builder")]
                if council_size == "duo"
                else [(None, "claim builder")]
            )
            for side, role in batches:
                batch_fallback = {
                    "claims": fallback_claims
                    if side is None
                    else [claim for claim in fallback_claims if claim["side"] == side]
                }
                if side == "pro":
                    task = "Create topic-specific YES-side claims. Use the cited source ids where relevant. Do not write NO-side claims."
                elif side == "con":
                    task = "Create topic-specific NO-side claims. Use the cited source ids where relevant. Do not write YES-side claims."
                else:
                    task = (
                        "Create topic-specific pro and con claims. Use the cited source ids where relevant. Do not copy "
                        "generic pilot, rollback, or implementation language unless the resolution itself is about implementation."
                    )

                async def generate(
                    role: str = role, batch_fallback: dict = batch_fallback, task: str = task
                ) -> _ClaimBatch:
                    result = await generate_structured(
                        self.provider,
                        role,
                        "claimOutput",
                        batch_fallback,
                        ClaimOutput,
                        config,
                        build_generation_prompt(task=task, framed=framed, sources=sources, fallback=batch_fallback),
                        run_id,
                    )
                    return _ClaimBatch(data=result.data, snapshot=result.snapshot, placeholder=result.placeholder)

                batch = await journal.run(f"claims:{role}", generate, _ClaimBatch)
                record_snapshot(batch.snapshot)
                holder["claims"] = holder["claims"] or batch.placeholder
                generated.extend(batch.data.claims)

            return StepResult(
                f"{len(generated)} source-linked claims generated.",
                [Claim(id=make_id("claim"), **claim.model_dump()) for claim in generated],
            )

        claims: list[Claim] = await step("claims", "opening", claims_step, list[Claim])
        if holder["claims"]:
            placeholders.claims = holder["claims"]
        self.emit(ClaimsEvent(claims=claims, placeholder=holder["claims"]))
        nodes, edges = build_argument_map(framed, claims, sources)
        self.emit(ArgumentMapEvent(nodes=nodes, edges=edges))

        # ----------------------------------------------------------- rounds
        stage("debating")
        all_fallback_turns = build_round_turns(teams, claims, sources, framed, config.max_rounds)
        present_rounds = [r for r in ROUND_ORDER if any(turn.round == r for turn in all_fallback_turns)]
        transcript: list[RoundTurn] = []

        for round_name in present_rounds:
            round_fallback = [turn for turn in all_fallback_turns if turn.round == round_name]
            if not round_fallback:
                continue
            round_holder: dict[str, PlaceholderInfo | None] = {"value": placeholders.turn(round_name)}
            replayed_round = journal.has(f"round:{round_name}")

            async def round_step(
                round_name: DebateRound = round_name,
                round_fallback: list[RoundTurn] = round_fallback,
                round_holder: dict[str, PlaceholderInfo | None] = round_holder,
            ) -> StepResult[list[RoundTurn]]:
                generated_turns: list[RoundTurn] = []
                if council_size == "duo" and round_name != "judge_review":
                    turn_batches = [
                        (f"pro advocate {role_for_round(round_name)}", [t for t in round_fallback if t.side == "pro"]),
                        (f"con advocate {role_for_round(round_name)}", [t for t in round_fallback if t.side == "con"]),
                    ]
                else:
                    turn_batches = [(role_for_round(round_name), round_fallback)]

                for role, batch_turns in turn_batches:
                    if not batch_turns:
                        continue
                    batch_fallback = {"turns": [_turn_template(turn) for turn in batch_turns]}

                    async def generate(
                        role: str = role,
                        batch_turns: list[RoundTurn] = batch_turns,
                        batch_fallback: dict = batch_fallback,
                    ) -> _TurnBatch:
                        result = await generate_structured(
                            self.provider,
                            role,
                            "debateTurnOutput",
                            batch_fallback,
                            DebateTurnOutput,
                            config,
                            build_generation_prompt(
                                task=turn_generation_task(council_size, batch_turns),
                                framed=framed,
                                sources=sources,
                                claims=claims,
                                teams=teams,
                                round=round_name,
                                turns=transcript,
                                expected_turns=batch_turns,
                                fallback=batch_fallback,
                            ),
                            run_id,
                        )
                        reconciled = reconcile_generated_turns(result.data.turns, batch_turns, config)
                        # Only name a model on turns a model actually wrote.
                        completed = [
                            RoundTurn(
                                **turn.model_dump(exclude={"content"}),
                                content=polish_debate_turn_content(turn.content, turn.side),
                                id=make_id("turn"),
                                created_at=now(),
                                model=None if result.placeholder else result.snapshot.model,
                            )
                            for turn in reconciled
                        ]
                        return _TurnBatch(
                            snapshot=result.snapshot, placeholder=result.placeholder, completed_turns=completed
                        )

                    batch = await journal.run(f"turn:{round_name}:{role}", generate, _TurnBatch)
                    record_snapshot(batch.snapshot)
                    round_holder["value"] = round_holder["value"] or batch.placeholder
                    generated_turns.extend(batch.completed_turns)
                    if self.stream_turns:
                        self.emit(
                            TurnsEvent(round=round_name, turns=batch.completed_turns, placeholder=batch.placeholder)
                        )

                return StepResult(
                    f"{len(generated_turns)} turns generated for {round_name.replace('_', ' ', 1)}.",
                    generated_turns,
                )

            turns_for_round: list[RoundTurn] = await step(
                f"round:{round_name}", trace_step_for_round(round_name), round_step, list[RoundTurn]
            )
            transcript.extend(turns_for_round)
            if round_holder["value"]:
                placeholders.set_turn(round_name, round_holder["value"])
            if not self.stream_turns or replayed_round:
                self.emit(TurnsEvent(round=round_name, turns=turns_for_round, placeholder=round_holder["value"]))

        # ---------------------------------------------------------- judging
        stage("judging")
        holder["scorecard"] = placeholders.scorecard

        async def scorecard_step() -> StepResult[Scorecard]:
            fallback = build_scorecard(claims, framed)
            result = await generate_structured(
                self.provider,
                "scorecard judge",
                "judgeScorecardOutput",
                fallback,
                JudgeScorecardOutput,
                config,
                build_generation_prompt(
                    task=SCORECARD_TASK,
                    framed=framed,
                    sources=sources,
                    claims=claims,
                    teams=teams,
                    turns=transcript,
                    fallback=fallback.dump(),
                ),
                run_id,
            )
            record_snapshot(result.snapshot)
            holder["scorecard"] = result.placeholder
            scorecard = Scorecard.model_validate(result.data.model_dump())
            return StepResult(
                f"Judge scored the debate as {result.data.recommendation}.",
                calibrate_scorecard_for_policy_burden(scorecard, framed, claims, transcript),
            )

        scorecard: Scorecard = await step("scorecard", "rebuttal", scorecard_step, Scorecard)
        if holder["scorecard"]:
            placeholders.scorecard = holder["scorecard"]
        self.emit(ScorecardEvent(scorecard=scorecard, placeholder=holder["scorecard"]))

        holder["summary"] = placeholders.summary

        async def summary_step() -> StepResult[DebateSummary]:
            fallback = build_summary(framed, claims, scorecard)
            result = await generate_structured(
                self.provider,
                "final summary",
                "finalSummaryOutput",
                fallback,
                FinalSummaryOutput,
                config,
                build_generation_prompt(
                    task=SUMMARY_TASK,
                    framed=framed,
                    sources=sources,
                    claims=claims,
                    teams=teams,
                    turns=transcript,
                    scorecard=scorecard,
                    fallback=FinalSummaryOutput.model_validate(fallback).dump(),
                ),
                run_id,
            )
            record_snapshot(result.snapshot)
            holder["summary"] = result.placeholder
            return StepResult(
                f"Recommendation: {scorecard.recommendation}.", normalize_summary(result.data, scorecard.confidence)
            )

        summary: DebateSummary = await step("summary", "judge", summary_step, DebateSummary)
        if holder["summary"]:
            placeholders.summary = holder["summary"]
        self.emit(SummaryEvent(summary=summary, placeholder=holder["summary"]))

        stage("complete")
        self.emit(CompleteEvent(run_id=run_id))
        model_snapshots = merge_model_snapshots(model_roster_from_config(config), snapshots)
        artifact_manifest = build_artifact_manifest(
            scouts=scouts,
            sources=sources,
            claims=claims,
            turns=transcript,
            scorecard=scorecard,
            model_snapshots=model_snapshots,
        )

        async def persist_step() -> str:
            return "Run assembled with stable artifact manifest for repository persistence."

        await run_step(trace, "persist", persist_step)

        return DebateRun(
            id=run_id,
            debate_id=debate_id,
            status="complete",
            started_at=started_at,
            completed_at=now(),
            council_size=council_size,
            events=events,
            scouts=scouts,
            teams=teams,
            sources=sources,
            claims=claims,
            argument_nodes=nodes,
            argument_edges=edges,
            turns=transcript,
            scorecard=scorecard,
            summary=summary,
            model_snapshots=model_snapshots,
            artifact_manifest=artifact_manifest,
            trace=list(trace),
            placeholders=placeholders.model_copy(deep=True),
        )


def _turn_template(turn: RoundTurn) -> dict[str, Any]:
    data = turn.dump()
    data.pop("id", None)
    data.pop("createdAt", None)
    return data


SCORECARD_TASK = (
    "Score the actual debate. NO is a fully valid winning answer. Do not reward YES by default. Choose lean_yes, "
    "conditional_yes, conditional_no, or lean_no whenever one side is even modestly stronger; use mixed only for a "
    "genuine near tie or unusable evidence. Notes must mention the strongest point from each side, the hinge that "
    "decides the debate, and why the verdict follows from the transcript. For broad policies involving children, "
    "schools, voting, animals, health, safety, or legal accommodations, require the YES side to prove the policy is "
    "safe, fair, administrable, and meaningfully better than the status quo; benefits that merely sound nice should "
    "not outweigh concrete safety, hygiene, supervision, disruption, access, or legal risks. If the broad and narrow "
    "versions of the question have different answers, prefer a conditional verdict and name that scope difference in "
    "category notes. Confidence above 0.65 is only justified when the winning side directly answered the strongest "
    "opposing concern."
)

SUMMARY_TASK = (
    "Write the final verdict for this exact resolution. Be willing to recommend either side when its case is "
    "stronger. Do not soften a negative result into uncertainty unless the scorecard is mixed. The headline and "
    "recommendation must name the debate hinge, the strongest point from each side, and the reason for the verdict in "
    "clear language. Headline: one complete sentence or headline phrase, around 90 characters or less; 120 is the hard "
    "maximum. Recommendation: 2 to 3 complete sentences, around 240 characters or less; 320 is the hard maximum. Never "
    "end mid-word, mid-clause, or with a dangling conjunction. If the copy is too long, rewrite it shorter instead of "
    "truncating it. If broad and narrow versions of the question have different answers, say that directly. Refer to "
    "the pro side and con side consistently. For high-impact policies, require the side proposing change to address "
    "concrete risks and implementation burdens."
)


# ------------------------------------------------------------------- prompts


def build_generation_prompt(
    *,
    task: str,
    framed: FramedDebate,
    fallback: Any,
    sources: list[EvidenceSource] | None = None,
    claims: list[Claim] | None = None,
    teams: DebateTeam | None = None,
    turns: list[RoundTurn] | None = None,
    expected_turns: list[RoundTurn] | None = None,
    scorecard: Scorecard | None = None,
    round: DebateRound | None = None,  # noqa: A002 - mirrors the TS field name
) -> str:
    prompt: dict[str, Any] = {
        "task": task,
        "rules": [
            "Return only JSON matching the requested schema.",
            "Make every visible sentence specific to the resolution and cited evidence.",
            "Do not preserve deterministic fallback wording when it is generic.",
            "Use clear, concise sentences and substantive debate moves.",
            "Do not write narrator voice in visible debate turns. Each advocate must speak as I or my side.",
            "Do not write 'studies show', 'research says', 'evidence shows', or similar unless the claim is tied to a "
            "relevant source id in this JSON. If the source is only a debate-method source or placeholder, use a "
            "modest phrase like 'one reason is' instead.",
            "Do not mention pilots, rollback triggers, implementation phases, local accountability, or stakeholder "
            "safeguards unless the resolution actually asks about an implementation decision.",
            "For broad words such as kids, students, phones, AI, pets, animals, school, voting, or elections, name the "
            "scope when it matters instead of arguing as if every version of the idea is the same.",
            *debate_transcript_rules(round),
            *scope_clarification_rules(framed),
            *judge_policy_rules(framed),
        ],
    }
    round_guide = build_round_guide(round, expected_turns, turns)
    if round_guide is not None:
        prompt["roundGuide"] = round_guide
    debate: dict[str, Any] = {"subject": framed.subject}
    if framed.context is not None:
        debate["context"] = framed.context
    debate.update(
        {
            "resolution": framed.resolution,
            "topicKind": framed.topic_kind,
            "highStakes": framed.high_stakes.dump() if framed.high_stakes else None,
        }
    )
    prompt["debate"] = debate
    if round is not None:
        prompt["round"] = round
    if sources is not None:
        prompt["sources"] = [
            {
                "id": s.id,
                "title": s.title,
                "publisher": s.publisher,
                "snippet": s.snippet,
                "quality": s.quality,
                "retrievedVia": s.retrieved_via,
            }
            for s in sources
        ]
    if claims is not None:
        prompt["claims"] = [
            {
                "id": c.id,
                "side": c.side,
                "text": c.text,
                "warrant": c.warrant,
                "evidenceSourceIds": c.evidence_source_ids,
                "confidence": c.confidence,
            }
            for c in claims
        ]
    if teams is not None:
        prompt["teams"] = {
            "pro": [{"id": a.id, "name": a.name, "role": a.role, "thesis": a.thesis} for a in teams.pro],
            "con": [{"id": a.id, "name": a.name, "role": a.role, "thesis": a.thesis} for a in teams.con],
            "judge": teams.judge.dump(),
        }
    if turns is not None:
        prompt["turns"] = [
            {
                "round": t.round,
                "agentName": t.agent_name,
                "side": t.side,
                "content": t.content,
                "claimIds": t.claim_ids,
                "sourceIds": t.source_ids,
            }
            for t in turns
        ]
    if scorecard is not None:
        prompt["scorecard"] = scorecard.dump()
    prompt["draftJsonToImprove"] = fallback
    return js_stringify(prompt, indent=2)


def build_round_guide(
    round: DebateRound | None,
    expected_turns: list[RoundTurn] | None,
    turns: list[RoundTurn] | None,  # noqa: A002
) -> Any:
    if not round or round in ("judge_review", "synthesis"):
        return None
    expected = expected_turns or []
    previous = turns or []

    if round == "rebuttal":
        questions = []
        for turn in expected:
            question = next(
                (c for c in reversed(previous) if c.round == "cross_examination" and c.side != turn.side), None
            )
            questions.append(
                {
                    "side": turn.side,
                    "speaker": turn.agent_name,
                    "opponentQuestion": question.content if question else None,
                }
            )
        return {
            "job": "Answer the opponent's Round 2 question before defending your side.",
            "questionsToAnswer": questions,
        }

    if round == "cross_examination":
        return {
            "job": "Ask exactly one pointed question that would make the opposing advocate defend the weakest point in its case.",
            "expectedQuestionCount": len(expected),
        }

    if round == "opening":
        return {
            "job": "Give a clear answer, the strongest reason, and one simple example.",
            "expectedTurns": [{"side": t.side, "speaker": t.agent_name} for t in expected],
        }

    if round == "closing":
        return {
            "job": "Weigh the tradeoff and tell the viewer why your side should win overall.",
            "expectedTurns": [{"side": t.side, "speaker": t.agent_name} for t in expected],
        }
    return None


_KIDS = re.compile(r"\b(kid|kids|child|children|minors?)\b", A)
_VOTING = re.compile(r"\b(vote|voting|election|elections)\b", A)


def _scope_text(framed: FramedDebate, include_context: bool = True) -> str:
    context = f" {framed.context or ''}" if include_context else ""
    return f"{framed.subject} {framed.resolution}{context}".lower()


def scope_clarification_rules(framed: FramedDebate) -> list[str]:
    normalized = _scope_text(framed)
    rules: list[str] = []
    if _KIDS.search(normalized):
        rules.append(
            "When the question says kids or children, do not silently treat all ages the same. If age matters, "
            "distinguish young children from older teens in one plain sentence."
        )
    if _VOTING.search(normalized) and _KIDS.search(normalized):
        rules.append(
            "For kids voting, distinguish the broad question 'all kids voting' from narrower ideas like 16- and "
            "17-year-olds voting in local elections; the verdict may differ by scope."
        )
    if re.search(r"\b(ai|artificial intelligence)\b", normalized, A):
        rules.append(
            "For AI questions, distinguish using AI as a helper from using AI to replace the student's own thinking."
        )
    if re.search(r"\b(phone|phones|cell phone|smartphone)\b", normalized, A):
        rules.append(
            "For phone questions, distinguish emergency access or learning tools from unrestricted entertainment use."
        )
    if re.search(r"\b(pet|pets|animal|animals)\b", normalized, A):
        rules.append(
            "For pet or animal questions, distinguish ordinary pets from trained service animals or supervised therapy programs."
        )
    return rules


def judge_policy_rules(framed: FramedDebate) -> list[str]:
    normalized = _scope_text(framed)
    school_or_child = bool(
        re.search(r"\b(school|student|students|kid|kids|child|children|classroom|teacher|teachers)\b", normalized, A)
    )
    safety_or_animal = bool(
        re.search(
            r"\b(pet|pets|animal|animals|dog|dogs|cat|cats|allerg|bite|hygiene|safety|service animal)\b", normalized, A
        )
    )
    civic_child = bool(re.search(r"\b(vote|voting|election|political|politics)\b", normalized, A)) and bool(
        re.search(r"\b(kid|kids|child|children|student|students)\b", normalized, A)
    )
    if not (school_or_child or civic_child or safety_or_animal):
        return []

    rules = [
        "Judge child-facing institutional policies using a burden-of-proof standard: the side changing the status quo "
        "must show concrete benefits plus workable safeguards, not just appealing intentions.",
        "Confidence above 0.65 requires that the winning side directly answered the strongest risks and implementation "
        "burdens with specific evidence or policy limits.",
    ]
    if school_or_child and safety_or_animal:
        rules.extend(
            [
                "For pets or animals in schools, distinguish broad pet permission from narrowly governed service animals "
                "or therapy programs. Service-animal access is not evidence that ordinary pets should be broadly allowed.",
                "For pets or animals in schools, weigh allergies, bites, fear/phobias, hygiene, food-service rules, "
                "distraction, supervision, liability, and unequal access. If YES only argues emotional support, "
                "motivation, or responsibility while NO raises these risks, prefer NO or at most a low-confidence "
                "conditional YES.",
            ]
        )
    if civic_child:
        rules.append(
            "For children voting in political elections, require YES to answer maturity, coercion, civic knowledge, "
            "administration, and guardianship concerns before a confident YES is justified."
        )
    return rules


def calibrate_scorecard_for_policy_burden(
    scorecard: Scorecard, framed: FramedDebate, claims: list[Claim], turns: list[RoundTurn]
) -> Scorecard:
    if not is_school_pets_resolution(framed):
        return scorecard

    yes_text = side_text("pro", claims, turns)
    no_text = side_text("con", claims, turns)
    yes_policy_limits = bool(
        re.search(
            r"\b(only|limited|limits?|designated|opt[- ]?out|permission|approved|service animals? only|therapy (dog|animal) program)\b",
            yes_text,
            A,
        )
    )
    control_patterns = [
        r"\b(vaccin|health record|vet|screened|trained)\b",
        r"\b(supervis|handler|adult|staff)\b",
        r"\b(allergy plan|allerg(y|ies)|phobia|fear)\b",
        r"\b(cleaning|hygiene protocol|sanit|food[- ]?service)\b",
        r"\b(rule|rules|policy|liabil|insurance)\b",
    ]
    yes_controls = sum(1 for pattern in control_patterns if re.search(pattern, yes_text, A))
    yes_addressed = yes_policy_limits and yes_controls >= 2
    no_raised_risks = bool(
        re.search(
            r"\b(allerg|bite|hygiene|sanit|supervis|liabil|phobia|fear|disrupt|food|safety|service animal)\b",
            no_text,
            A,
        )
    )

    if not is_yes_recommendation(scorecard.recommendation) and scorecard.recommendation != "mixed":
        return scorecard

    if yes_addressed or (not no_raised_risks and scorecard.recommendation != "mixed"):
        return scorecard.model_copy(update={"confidence": min(scorecard.confidence, 0.62)})

    confidence = (
        min(max(scorecard.confidence, 0.62), 0.66)
        if scorecard.recommendation == "mixed"
        else min(scorecard.confidence, 0.6)
    )
    categories = []
    for category in scorecard.categories:
        if category.name in ("risk", "practicality"):
            categories.append(
                ScoreCategory(
                    name=category.name,
                    pro=min(category.pro, category.con - 0.4),
                    con=max(category.con, category.pro + 0.8),
                    note=(
                        "For broad pets-at-school permission, generic learning or emotional-support benefits do not "
                        "overcome unaddressed safety, allergy, hygiene, supervision, and disruption risks."
                    ),
                )
            )
        else:
            categories.append(category)
    return Scorecard(recommendation="conditional_no", confidence=confidence, categories=categories)


def is_school_pets_resolution(framed: FramedDebate) -> bool:
    normalized = _scope_text(framed, include_context=False)
    return bool(re.search(r"\b(school|classroom|student|students|kid|kids|child|children)\b", normalized, A)) and bool(
        re.search(r"\b(pet|pets|animal|animals|dog|dogs|cat|cats)\b", normalized, A)
    )


def is_yes_recommendation(recommendation: str) -> bool:
    return recommendation in ("lean_yes", "conditional_yes")


def side_text(side: str, claims: list[Claim], turns: list[RoundTurn]) -> str:
    return " ".join(
        [*(f"{c.text} {c.warrant}" for c in claims if c.side == side), *(t.content for t in turns if t.side == side)]
    ).lower()


def debate_transcript_rules(round: DebateRound | None) -> list[str]:  # noqa: A002
    if not round:
        return []
    length_rules = [
        "Aim for about 30-60 words in each turn's content. Prefer the shorter end when the point is clear; do not pad "
        "a short answer or question to reach the target.",
        "Use one short paragraph with 2 or 3 brief sentences, or one question for cross-examination. Make one main "
        "point; cut filler, repeated setup, and extra examples.",
        "Finish every sentence. If your draft is too long, rewrite it more simply before returning it; never truncate "
        "it or leave a thought unfinished.",
    ]
    if round in ("judge_review", "synthesis"):
        return [
            *length_rules,
            "Briefly name the strongest point on each side and the deciding tradeoff; do not recap every round.",
        ]

    common = [
        *length_rules,
        "Visible debate turns should read like a clean transcript of an advocate speaking, not like a narrator summarizing a side.",
        "Each advocate must speak in first person for its own argument: use I, me, my, or my side.",
        "When referring to the other debater, say my opponent, the opposing advocate, you, or your side.",
        "Avoid repeating a point from an earlier round unless this turn adds a new example, answers the opponent "
        "directly, or explains why one concern matters more.",
        "Do not include the speaker name inside content; agentName already identifies the speaker.",
    ]
    if round == "opening":
        return [
            *common,
            "Opening round job: state your answer and one strongest reason. Add a brief concrete example only if needed "
            "to make that reason clear. Do not rebut yet unless absolutely necessary.",
            "State the position in first person and avoid narrator-style labels such as 'the pro side' or 'the con side'.",
        ]
    if round == "cross_examination":
        return [
            *common,
            "Cross-examination round job: ask exactly one short, pointed question to the opposing advocate, usually "
            "15-35 words, without a long preamble. The content must end with a question mark.",
            "Do not summarize both sides in this round. Do not answer your own question.",
            "Good question patterns: 'If your plan..., why...?' or 'How would you answer...?'",
        ]
    if round == "rebuttal":
        return [
            *common,
            "Comeback round job: answer one specific thing the opponent said, then explain why your side still wins that clash.",
            "If this round has an opponent question in roundGuide.questionsToAnswer, answer that exact question first. "
            "Do not dodge it or switch to a different issue.",
            "Refer to the opponent's point in a short phrase, without repeating their argument. Give one direct answer "
            "and why it matters.",
        ]
    if round == "closing":
        return [
            *common,
            "Closing round job: explain why your side should win overall. Weigh the tradeoff; do not introduce a brand-new argument.",
            "Use a direct spoken close that identifies the decisive reason.",
            "Do not recap every point or use labels like 'The YES side has shown'. State the one decisive tradeoff and "
            "why it favors your answer.",
        ]
    return common


# ------------------------------------------------------------------ polishing


def _sub(pattern: str, replacement: str, text: str, flags: int = 0) -> str:
    return re.sub(pattern, replacement, text, flags=flags | A)


def polish_debate_turn_content(content: str, side: str) -> str:
    polished = content
    for pattern, replacement in [
        (r"\bYou says\b", "You said"),
        (r"\byou says\b", "you said"),
        (r"\bYou says that\b", "You said that"),
        (r"\byou says that\b", "you said that"),
        (r"\bYou say that\b", "You said that"),
        (r"\byou say that\b", "you said that"),
        (r"\bYou argues?\b", "You argued"),
        (r"\byou argues?\b", "you argued"),
        (r"\s+([,.?!])", r"\1"),
        (r"\s{2,}", " "),
    ]:
        polished = _sub(pattern, replacement, polished)
    polished = polished.strip()

    if side == "pro":
        polished = polish_own_side_narration(polished, "YES", "NO")
    elif side == "con":
        polished = polish_own_side_narration(polished, "NO", "YES")
    return polish_sentence_starts(polish_narrator_side_labels(polished, side))


def polish_own_side_narration(content: str, own: str, opponent: str) -> str:
    for pattern, replacement in [
        (rf"\bThe {own} side has shown that\b", "I have shown that"),
        (rf"\bThe {own} side has shown\b", "I have shown"),
        (rf"\bThe {own} side argues that\b", "I argue that"),
        (rf"\bThe {own} side argues\b", "I argue"),
        (rf"\bThe {own} side points out that\b", "I point out that"),
        (rf"\bThe {own} side points out\b", "I point out"),
        (rf"\bThe {own} side claims that\b", "I claim that"),
        (rf"\bThe {own} side claims\b", "I claim"),
        (rf"\bThe {own} side\b", "my side"),
        (rf"\bthe {own} case\b", "my case"),
        (rf"\bThe {opponent} side\b", "my opponent"),
        (rf"\bthe {opponent} case\b", "my opponent's case"),
    ]:
        content = _sub(pattern, replacement, content, re.I)
    return content


def _tidy(content: str) -> str:
    return _sub(r"\s{2,}", " ", _sub(r"\s+([,.?!])", r"\1", content)).strip()


def polish_narrator_side_labels(content: str, side: str) -> str:
    if side not in ("pro", "con"):
        for pattern, replacement in [
            (r"\bthe YES side\b", "the pro side"),
            (r"\bYES side\b", "pro side"),
            (r"\bthe NO side\b", "the con side"),
            (r"\bNO side\b", "con side"),
        ]:
            content = _sub(pattern, replacement, content, re.I)
        return _tidy(content)

    own = "YES" if side == "pro" else "NO"
    opponent = "NO" if side == "pro" else "YES"
    for pattern, replacement in [
        (rf"\bThe {own} side\s+(?:says|said)\s+that\b", "I say that"),
        (rf"\bThe {own} side\s+(?:says|said)\b", "I say"),
        (rf"\b{own} side\s+(?:says|said)\s+that\b", "I say that"),
        (rf"\b{own} side\s+(?:says|said)\b", "I say"),
        (rf"\bThe {opponent} side\s+(?:says|said)\s+that\b", "my opponent says that"),
        (rf"\bThe {opponent} side\s+(?:says|said)\b", "my opponent says"),
        (rf"\b{opponent} side\s+(?:says|said)\s+that\b", "my opponent says that"),
        (rf"\b{opponent} side\s+(?:says|said)\b", "my opponent says"),
        (rf"\bThe {own} side\b", "my side"),
        (rf"\bthe {own} side\b", "my side"),
        (rf"\b{own} side\b", "my side"),
        (rf"\bThe {opponent} side\b", "my opponent"),
        (rf"\bthe {opponent} side\b", "my opponent"),
        (rf"\b{opponent} side\b", "my opponent"),
        (r"\bthe pro side\b", "my side" if side == "pro" else "my opponent"),
        (r"\bthe con side\b", "my side" if side == "con" else "my opponent"),
        (r"\bpro side\b", "my side" if side == "pro" else "my opponent"),
        (r"\bcon side\b", "my side" if side == "con" else "my opponent"),
    ]:
        content = _sub(pattern, replacement, content, re.I)
    return _tidy(content)


def polish_sentence_starts(content: str) -> str:
    for pattern, replacement in [
        (r"([.!?]\s+)my\b", r"\1My"),
        (r"([.!?]\s+)i\b", r"\1I"),
        (r"([.!?]\s+)the opposing advocate\b", r"\1The opposing advocate"),
        (r"([.!?]\s+)my opponent\b", r"\1My opponent"),
    ]:
        content = _sub(pattern, replacement, content)
    return content.strip()


def polish_judge_visible_copy(value: str) -> str:
    for pattern, replacement in [
        (r"\bthe YES side\b", "the pro side"),
        (r"\bYES side\b", "pro side"),
        (r"\bthe NO side\b", "the con side"),
        (r"\bNO side\b", "con side"),
    ]:
        value = _sub(pattern, replacement, value, re.I)
    return _tidy(value)


def turn_generation_task(council_size: CouncilSize, expected_turns: list[RoundTurn]) -> str:
    if council_size != "duo":
        return (
            "Write this debate round for the exact resolution. Keep the same agent ids, names, sides, round, claim ids, "
            "and source ids, but make the content sound like a live debate transcript: first-person speakers, direct "
            "clash, clear scope, and no narrator-style side summaries."
        )
    expected = "; ".join(f'{t.agent_name} must be side "{t.side}" in round "{t.round}"' for t in expected_turns)
    return (
        f"Write only the requested debate turn or turns for the exact question. {expected}. Return exactly "
        f"{len(expected_turns)} turn(s), preserving each requested agent id, agent name, side, round, claim ids, and "
        "source ids. The visible content must sound like that advocate speaking in first person, not a narrator "
        "summarizing a side. Refer to the other debater as my opponent, the opposing advocate, you, or your side. Make "
        "the content concise, topic-specific, grounded in the claims and evidence, clear about scope when the question "
        "is broad, and meaningfully different from earlier turns."
    )


def reconcile_generated_turns(
    generated: list[DebateTurnOutputItem], expected: list[RoundTurn], config: DebateRuntimeConfig
) -> list[DebateTurnOutputItem]:
    reconciled: list[DebateTurnOutputItem | None] = []
    for want in expected:
        got = next(
            (t for t in generated if t.round == want.round and t.side == want.side and t.agent_id == want.agent_id),
            None,
        )
        if got is None:
            reconciled.append(None)
            continue
        reconciled.append(
            got.model_copy(
                update={
                    "round": want.round,
                    "side": want.side,
                    "agent_id": want.agent_id,
                    "agent_name": want.agent_name,
                    "claim_ids": got.claim_ids if got.claim_ids else want.claim_ids,
                    "source_ids": got.source_ids if got.source_ids else want.source_ids,
                }
            )
        )
    if all(turn is not None for turn in reconciled):
        return reconciled  # type: ignore[return-value]
    if not config.allow_deterministic_fallbacks:
        raise RuntimeError("Generated debate turn did not preserve the requested speaker, side, and round.")
    return [DebateTurnOutputItem.model_validate(_turn_template(turn)) for turn in expected]


def normalize_summary(summary: FinalSummaryOutput, fallback_confidence: float) -> DebateSummary:
    confidence = summary.confidence if summary.confidence is not None else fallback_confidence
    return DebateSummary(
        headline=polish_judge_visible_copy(summary.headline),
        recommendation=polish_judge_visible_copy(summary.recommendation),
        strongest_pro=[polish_judge_visible_copy(item) for item in summary.strongest_pro],
        strongest_con=[polish_judge_visible_copy(item) for item in summary.strongest_con],
        unresolved_uncertainties=[polish_judge_visible_copy(item) for item in summary.unresolved_uncertainties],
        what_would_change_mind=[polish_judge_visible_copy(item) for item in summary.what_would_change_mind],
        confidence=confidence / 100 if confidence > 1 else confidence,
        high_stakes_disclaimer=polish_judge_visible_copy(summary.high_stakes_disclaimer)
        if summary.high_stakes_disclaimer
        else None,
    )


def build_artifact_manifest(
    *,
    scouts: list[StanceScout],
    sources: list[EvidenceSource],
    claims: list[Claim],
    turns: list[RoundTurn],
    scorecard: Scorecard,
    model_snapshots: list[ModelSnapshot],
) -> list[RunArtifact]:
    created_at = now()

    def artifact(kind: str, label: str, count: int) -> RunArtifact:
        return RunArtifact(id=make_id("artifact"), kind=kind, label=label, record_count=count, created_at=created_at)  # type: ignore[arg-type]

    return [
        artifact("run_state", "Workflow run state", 1),
        artifact("scouts", "Structured scout outputs", len(scouts)),
        artifact("evidence", "Evidence source ledger", len(sources)),
        artifact("claims", "Generated claims", len(claims)),
        artifact("turns", "Debate transcript turns", len(turns)),
        artifact("scorecard", "Judge scorecard", len(scorecard.categories)),
        artifact("summary", "Final summary", 1),
        artifact("models", "Model snapshots", len(model_snapshots)),
    ]


def product_notes() -> list[ProductNote]:
    return [
        ProductNote(
            id="note-debate-showcase",
            title="Debate Showcase",
            mode="debate_showcase",
            note="Future mode for highly polished, shareable debates with stronger character voice, pacing, and presentation quality.",
            priority="candidate",
        ),
        ProductNote(
            id="note-model-lab",
            title="Model Lab",
            mode="model_lab",
            note="Future mode for comparing model/operator performance by topic, citation quality, latency, cost, and judge preference.",
            priority="research",
        ),
    ]


# ------------------------------------------------------ deterministic content


def build_stance_scouts(framed: FramedDebate, config: DebateRuntimeConfig) -> list[StanceScout]:
    base = [
        ("Strategic Optimist", config.yes_model, "upside, option value, and second-order gains", "pro"),
        ("Risk Skeptic", config.no_model, "failure modes, hidden costs, and reversibility", "con"),
        ("Empirical Referee", config.judge_model, "quality of evidence, base rates, and uncertainty", "neutral"),
        (
            "Implementation Pragmatist",
            config.yes_model,
            "execution design, sequencing, and measurable checkpoints",
            "pro",
        ),
        ("Equity Auditor", config.no_model, "distributional impact, incentives, and affected stakeholders", "con"),
    ]
    scouts = []
    for index, (name, model, lens, side) in enumerate(base):
        if side == "con":
            strongest = [
                f"The resolution may overstate what the evidence proves about {framed.subject}.",
                "Competing definitions, timeframes, or affected audiences may change the answer.",
                "The NO side should identify what the YES side is leaving out.",
            ]
        elif side == "pro":
            strongest = [
                f"The resolution may be defensible if the best evidence supports {framed.subject}.",
                "The YES side should define the comparison standard and defend it consistently.",
                "The alternative position may ignore important second-order or indirect effects.",
            ]
        else:
            strongest = [
                "The decision turns on evidence quality, definitions, and scope.",
                "Both sides need source-backed claims and explicit uncertainty.",
                "The synthesis should say what evidence would change the recommendation.",
            ]
        scouts.append(
            StanceScout(
                id=make_id("scout"),
                name=name,
                lens=lens,
                side=side,  # type: ignore[arg-type]
                thesis=build_scout_thesis(side, lens, framed),
                assumptions=[
                    f"The debate is treated as a {framed.topic_kind} question.",
                    "The final answer should surface tradeoffs rather than pretend the issue is settled.",
                    "Evidence quality matters more than rhetorical force."
                    if side == "neutral"
                    else f"The {side} side should present the strongest good-faith version of its case.",
                ],
                strongest_arguments=strongest,
                model=f"{model}{' (judge-calibrated)' if index == 2 else ''}",
            )
        )
    return scouts


def build_scout_thesis(side: str, lens: str, framed: FramedDebate) -> str:
    if side == "pro":
        return f"From a {lens} lens, {framed.resolution} is plausible if the strongest evidence supports that framing."
    if side == "con":
        return f"From a {lens} lens, {framed.resolution} may fail if the comparison standard or evidence base favors the opposing case."
    return f"From a {lens} lens, the right answer depends on evidence strength, scope, definitions, and uncertainty."


def build_debate_teams(scouts: list[StanceScout], council_size: CouncilSize = "quartet") -> DebateTeam:
    def to_agent(scout: StanceScout, role: str, side: str) -> DebateAgent:
        return DebateAgent(
            id=make_id("agent"), name=scout.name, side=side, model=scout.model, role=role, thesis=scout.thesis
        )  # type: ignore[arg-type]

    pro_scouts = [s for s in scouts if s.side == "pro"]
    con_scouts = [s for s in scouts if s.side == "con"]
    neutral_scouts = [s for s in scouts if s.side == "neutral"]
    if not scouts:
        raise ValueError("Cannot build debate teams: no stance scouts were produced.")
    any_scout = scouts[0]

    def pick(primary: list[StanceScout], index: int) -> StanceScout:
        for candidates, position in ((primary, index), (primary, 0), (neutral_scouts, index), (neutral_scouts, 0)):
            if len(candidates) > position:
                return candidates[position]
        return any_scout

    judge_scout = neutral_scouts[0] if neutral_scouts else any_scout
    # In duo mode the single pro and con agent each speak in every round.
    if council_size == "duo":
        pro = [to_agent(pick(pro_scouts, 0), "pro debater", "pro")]
        con = [to_agent(pick(con_scouts, 0), "con debater", "con")]
    else:
        pro = [
            to_agent(pick(pro_scouts, 0), "opening case", "pro"),
            to_agent(pick(pro_scouts, 1), "implementation rebuttal", "pro"),
        ]
        con = [
            to_agent(pick(con_scouts, 0), "risk case", "con"),
            to_agent(pick(con_scouts, 1), "stakeholder rebuttal", "con"),
        ]

    return DebateTeam(
        pro=pro,
        con=con,
        judge=DebateJudge(
            id=make_id("judge"),
            name="Neutral Synthesis Judge",
            model=judge_scout.model,
            role="score evidence, risks, uncertainty, and decision usefulness",
        ),
    )


def build_claims(framed: FramedDebate, sources: list[EvidenceSource]) -> list[Claim]:
    source_ids = [s.id for s in sources] or ["src-unavailable"]

    def pick(index: int) -> list[str]:
        return [source_ids[index % len(source_ids)]]

    subject = re.sub(r"[.?!]+$", "", framed.subject)

    def source_title(index: int) -> str:
        return sources[index % len(sources)].title if sources else "the cited evidence"

    civic = bool(re.search(r"\b(kids|children|minors)\b", subject, A | re.I)) and bool(
        re.search(r"\b(vote|voting|election)\b", subject, A | re.I)
    )

    def claim(side: str, text: str, warrant: str, index: int, civic_conf: float, conf: float) -> Claim:
        return Claim(
            id=make_id("claim"),
            side=side,  # type: ignore[arg-type]
            text=text,
            warrant=warrant,
            evidence_source_ids=pick(index),
            confidence=civic_conf if civic else conf,
        )

    return [
        claim(
            "pro",
            f'The pro case can prevail if it clearly explains what would make "{subject}" a good idea and supports that claim with more than one kind of evidence.',
            f'A source such as "{source_title(0)}" can help show the scope, mechanisms, or real-world reach behind the pro position.',
            0,
            0.58,
            0.72,
        ),
        claim(
            "pro",
            "The pro case strengthens when the benefits are material and reach the people affected by the decision.",
            "A strong pro case should count both direct effects and important downstream consequences.",
            1,
            0.56,
            0.68,
        ),
        claim(
            "pro",
            "The pro case should show that the proposed change improves outcomes relative to the status quo.",
            "Downstream effects can matter as much as immediate or obvious effects when judging a contested resolution.",
            2,
            0.54,
            0.64,
        ),
        claim(
            "con",
            f'The con case can prevail if the evidence does not show that "{subject}" would work better than the current approach.',
            f'A source such as "{source_title(3)}" can expose whether the pro side is overstating reach relative to the alternative.',
            3,
            0.82,
            0.7,
        ),
        claim(
            "con",
            "The con case strengthens by separating what sounds appealing from what is actually proven to help.",
            "A position can be rhetorically attractive while a rival explanation or benchmark does more actual work.",
            4,
            0.78,
            0.66,
        ),
        claim(
            "con",
            "The answer may change depending on which dimension of the question receives the most weight.",
            "A precise verdict should name the dimension being judged rather than collapsing all forms of evidence into one score.",
            5,
            0.8,
            0.74,
        ),
    ]


def build_argument_map(
    framed: FramedDebate, claims: list[Claim], sources: list[EvidenceSource]
) -> tuple[list[ArgumentNode], list[ArgumentEdge]]:
    root = "resolution"
    nodes = [
        ArgumentNode(
            id=root,
            kind="resolution",
            side="neutral",
            label=framed.resolution,
            detail=f"Classified as a {framed.topic_kind} debate.",
        )
    ]
    edges: list[ArgumentEdge] = []
    for claim in claims:
        nodes.append(
            ArgumentNode(
                id=claim.id,
                kind="claim",
                side=claim.side,
                label="Pro claim" if claim.side == "pro" else "Con claim",
                detail=claim.text,
            )
        )
        edges.append(
            ArgumentEdge(
                id=make_id("edge"),
                source=claim.id,
                target=root,
                relation="supports" if claim.side == "pro" else "challenges",
            )
        )
    for source in sources[:6]:
        node_id = f"evidence-{source.id}"
        nodes.append(
            ArgumentNode(
                id=node_id,
                kind="evidence",
                side="neutral",
                label=source.publisher,
                detail=source.title,
                source_id=source.id,
            )
        )
        target = next((c for c in claims if source.id in c.evidence_source_ids), None)
        if target:
            edges.append(ArgumentEdge(id=make_id("edge"), source=node_id, target=target.id, relation="supports"))
    nodes.append(
        ArgumentNode(
            id="uncertainty",
            kind="uncertainty",
            side="neutral",
            label="Main uncertainty",
            detail="Would the evidence and incentives still hold in this user's exact context?",
        )
    )
    edges.append(ArgumentEdge(id=make_id("edge"), source="uncertainty", target=root, relation="qualifies"))
    return nodes, edges


def _lowercase_first(value: str) -> str:
    return value[:1].lower() + value[1:]


def _source_label(sources: list[EvidenceSource], source_id: str | None) -> str:
    source = next((s for s in sources if s.id == source_id), sources[0] if sources else None)
    return f"{source.publisher}: {source.title}" if source else "the available evidence"


def build_round_turns(
    teams: DebateTeam, claims: list[Claim], sources: list[EvidenceSource], framed: FramedDebate, max_rounds: int = 3
) -> list[RoundTurn]:
    pro_claims = [c for c in claims if c.side == "pro"]
    con_claims = [c for c in claims if c.side == "con"]
    source_ids = [s.id for s in sources[:4]]
    pro_lead = pro_claims[0].text if pro_claims else f"The pro side supports {framed.resolution}."
    pro_second = pro_claims[1].text if len(pro_claims) > 1 else pro_lead
    con_lead = con_claims[0].text if con_claims else f"The con side challenges {framed.resolution}."
    pro_evidence = _source_label(
        sources, pro_claims[0].evidence_source_ids[0] if pro_claims and pro_claims[0].evidence_source_ids else None
    )
    con_evidence = _source_label(
        sources, con_claims[0].evidence_source_ids[0] if con_claims and con_claims[0].evidence_source_ids else None
    )
    # In duo mode collapse the "second voice" onto the same agent so every
    # round still has both sides speaking.
    is_duo = len(teams.pro) == 1 and len(teams.con) == 1
    pro_a = teams.pro[0]
    pro_b = teams.pro[1] if len(teams.pro) > 1 else teams.pro[0]
    con_a = teams.con[0]
    con_b = teams.con[1] if len(teams.con) > 1 else teams.con[0]

    def ids_at(items: list[Claim], *indexes: int) -> list[str]:
        return [items[i].id for i in indexes if i < len(items)]

    def turn(
        round_name: DebateRound, agent: DebateAgent | DebateJudge, side: str, content: str, claim_ids: list[str]
    ) -> RoundTurn:
        return RoundTurn(
            id=make_id("turn"),
            round=round_name,
            agent_id=agent.id,
            agent_name=agent.name,
            side=side,  # type: ignore[arg-type]
            content=content,
            claim_ids=claim_ids,
            source_ids=source_ids,
            created_at=now(),
        )

    turns = [
        turn(
            "opening",
            pro_a,
            "pro",
            f"{pro_a.name}: I think YES. My main reason is this: {pro_lead} One helpful source is {pro_evidence}.",
            [c.id for c in pro_claims[:2]],
        ),
        turn(
            "opening",
            con_a,
            "con",
            f"{con_a.name}: I think NO. My main reason is this: {con_lead} One helpful source is {con_evidence}.",
            [c.id for c in con_claims[:2]],
        ),
        turn(
            "cross_examination",
            pro_b,
            "pro",
            f"{pro_b.name}: My opponent, why should that concern matter more than my reason that {_lowercase_first(pro_second)}?",
            ids_at(pro_claims, 1) + ids_at(con_claims, 1),
        ),
        turn(
            "cross_examination",
            con_b,
            "con",
            f"{con_b.name}: My opponent, what evidence would prove that {_lowercase_first(pro_lead)} enough to outweigh the risks?",
            ids_at(con_claims, 2) + ids_at(pro_claims, 0),
        ),
        turn(
            "rebuttal",
            pro_a,
            "pro",
            f"{pro_a.name}: My opponent raises a fair worry, but I still think YES wins if the benefits are broad, deep, and useful later.",
            [c.id for c in pro_claims],
        ),
        turn(
            "rebuttal",
            con_a,
            "con",
            f"{con_a.name}: My opponent's case depends on how we count the evidence. I still think NO wins if the risks or missing proof matter more than the promised benefits.",
            [c.id for c in con_claims],
        ),
        turn(
            "closing",
            pro_b,
            "pro",
            f"{pro_b.name}: Vote YES because my side explains more of the important facts and consequences.",
            [c.id for c in pro_claims],
        ),
        turn(
            "closing",
            con_b,
            "con",
            f"{con_b.name}: Vote NO because my side explains the evidence better when both sides are judged by the same standard.",
            [c.id for c in con_claims],
        ),
        turn(
            "judge_review",
            teams.judge,
            "neutral",
            f"{teams.judge.name}: The verdict depends on which standard matters most. YES needs to prove broad benefits; NO needs to show the other benchmark explains more.",
            [c.id for c in claims],
        ),
    ]
    order: list[DebateRound] = ["opening", "cross_examination", "rebuttal", "closing"]
    active_count = len(order) if is_duo else min(max_rounds, len(order))
    active = set(order[:active_count])
    return [t for t in turns if t.round == "judge_review" or t.round in active]


def build_scorecard(claims: list[Claim], framed: FramedDebate) -> Scorecard:
    pro_conf = average([c.confidence for c in claims if c.side == "pro"])
    con_conf = average([c.confidence for c in claims if c.side == "con"])
    adjustment = 0.2 if framed.topic_kind in ("decision", "comparison") else 0
    pro_base = js_round((pro_conf * 10 + adjustment) * 10) / 10
    con_base = js_round(con_conf * 10 * 10) / 10
    spread = pro_base - con_base
    if spread > 0.75:
        recommendation = "lean_yes"
    elif spread > 0.15:
        recommendation = "conditional_yes"
    elif spread < -0.75:
        recommendation = "lean_no"
    elif spread < -0.15:
        recommendation = "conditional_no"
    else:
        recommendation = "mixed"

    return Scorecard(
        recommendation=recommendation,  # type: ignore[arg-type]
        confidence=min(0.86, max(0.54, 0.64 + abs(spread) / 18)),
        categories=[
            ScoreCategory(
                name="evidence",
                pro=pro_base,
                con=con_base,
                note=f"Both sides need evidence that directly speaks to {framed.subject}.",
            ),
            ScoreCategory(
                name="practicality",
                pro=min(10, pro_base + 0.7),
                con=max(1, con_base - 0.2),
                note="The pro case strengthens when it defines the comparison standard and applies it consistently.",
            ),
            ScoreCategory(
                name="risk",
                pro=max(1, pro_base - 0.8),
                con=min(10, con_base + 0.8),
                note="The con case is strongest when it exposes overbroad definitions or weak evidence transfer.",
            ),
            ScoreCategory(
                name="fairness",
                pro=max(1, pro_base - 0.2),
                con=min(10, con_base + 0.3),
                note="The judgment should not privilege a familiar or attractive framing over the strongest evidence without saying so.",
            ),
            ScoreCategory(
                name="reversibility",
                pro=min(10, pro_base + 0.5),
                con=max(1, con_base - 0.4),
                note="The verdict can change if the controlling metric changes.",
            ),
        ],
    )


def short_claim(content: str | None, fallback: str) -> str:
    text = re.sub(r"\s+", " ", content if content is not None else fallback).strip()
    if len(text) <= 78:
        return text
    sliced = text[:78].rstrip()
    last_space = sliced.rfind(" ")
    shortened = sliced[:last_space] if last_space > 44 else sliced
    return re.sub(r"[,:;.-]+$", "", shortened)


def build_summary(framed: FramedDebate, claims: list[Claim], scorecard: Scorecard) -> dict[str, Any]:
    pro_claims = [c for c in claims if c.side == "pro"]
    con_claims = [c for c in claims if c.side == "con"]
    scope = summary_scope_uncertainties(framed)
    mind_changers = summary_scope_mind_changers(framed)
    summary: dict[str, Any] = {
        "headline": "The judge weighs the strongest arguments from both sides.",
        "recommendation": (
            f"The verdict is {scorecard.recommendation.replace('_', ' ', 1)}. The pro side's strongest point is "
            f"{short_claim(pro_claims[0].text if pro_claims else None, 'the idea could help')}. The con side's strongest "
            f"point is {short_claim(con_claims[0].text if con_claims else None, 'the idea may be risky or too broad')}."
        ),
        "strongestPro": [c.text for c in pro_claims],
        "strongestCon": [c.text for c in con_claims],
        "unresolvedUncertainties": [
            *scope,
            "Whether broad appeal should count as much as deeper expert or institutional support.",
            "Whether the cited evidence compares both sides using the same standard.",
        ],
        "whatWouldChangeMind": [
            *mind_changers,
            "Comparative evidence that strongly favors one side.",
            "A clearer definition of the controlling standard that changes which evidence matters most.",
        ],
        "confidence": scorecard.confidence,
    }
    if framed.high_stakes:
        summary["highStakesDisclaimer"] = framed.high_stakes.message
    return summary


def summary_scope_uncertainties(framed: FramedDebate) -> list[str]:
    normalized = _scope_text(framed)
    if _VOTING.search(normalized) and _KIDS.search(normalized):
        return [
            "Whether kids means all children or older teens, such as 16- and 17-year-olds.",
            "Whether the question is about local elections, school votes, or national political elections.",
        ]
    if _KIDS.search(normalized):
        return ["Whether the answer changes for young children versus older teens."]
    if re.search(r"\b(ai|artificial intelligence)\b", normalized, A):
        return ["Whether AI is being used as a helper or as a replacement for the student's own thinking."]
    if re.search(r"\b(phone|phones|cell phone|smartphone)\b", normalized, A):
        return ["Whether the rule allows limited school uses or unrestricted phone use."]
    if re.search(r"\b(pet|pets|animal|animals)\b", normalized, A):
        return [
            "Whether the rule covers ordinary pets or only trained service animals and supervised therapy programs."
        ]
    return ["Which definition or standard should control the verdict."]


def summary_scope_mind_changers(framed: FramedDebate) -> list[str]:
    normalized = _scope_text(framed)
    if _VOTING.search(normalized) and _KIDS.search(normalized):
        return [
            "Evidence that older teen voters can participate responsibly in the election type being discussed.",
            "A clear plan for maturity, coercion, civic knowledge, and administration concerns.",
        ]
    return []


def trace_step_for_round(round_name: DebateRound) -> TraceStep:
    return {
        "opening": "opening",
        "cross_examination": "cross_exam",
        "rebuttal": "rebuttal",
        "closing": "closing",
        "judge_review": "judge_review",
    }.get(round_name, "judge")  # type: ignore[return-value]


def role_for_round(round_name: DebateRound) -> str:
    """Matched against routing keywords in `model_for_role`."""
    return {
        "opening": "opening round",
        "cross_examination": "cross-examination round",
        "rebuttal": "rebuttal round",
        "closing": "closing round",
        "judge_review": "judge review round",
    }.get(round_name, "synthesis round")
