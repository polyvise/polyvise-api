"""Domain types — a field-for-field port of `src/debate/types.ts` and `src/runs/types.ts`."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import Field

from .base import CamelModel, Opt

Number = Union[int, float]

DebateStatus = Literal["queued", "framing", "researching", "debating", "judging", "complete", "failed", "partial"]
DEBATE_STATUSES: tuple[str, ...] = (
    "queued",
    "framing",
    "researching",
    "debating",
    "judging",
    "complete",
    "failed",
    "partial",
)

TopicKind = Literal["policy", "value", "empirical", "decision", "comparison"]
TOPIC_KINDS: tuple[str, ...] = ("policy", "value", "empirical", "decision", "comparison")

DebateMode = Literal["hybrid_council", "consensus", "advisory_panel"]
RunMode = DebateMode
EvidenceMode = Literal["cited"]
PerspectiveSide = Literal["pro", "con", "neutral"]
AdvocateSide = Literal["pro", "con"]
CouncilSize = Literal["duo", "quartet"]
DebateRound = Literal["opening", "cross_examination", "rebuttal", "closing", "judge_review", "synthesis"]
PanelLensId = Literal["economist", "ethicist", "operator", "skeptic"]
PANEL_LENS_IDS: tuple[PanelLensId, ...] = ("economist", "ethicist", "operator", "skeptic")
ConsensusStance = Literal["strongly_agree", "agree", "neutral", "disagree", "strongly_disagree"]
CONSENSUS_STANCES: tuple[str, ...] = ("strongly_agree", "agree", "neutral", "disagree", "strongly_disagree")
Recommendation = Literal["conditional_yes", "lean_yes", "mixed", "lean_no", "conditional_no"]
ScoreCategoryName = Literal["evidence", "practicality", "risk", "fairness", "reversibility"]

TraceStep = Literal[
    "frame",
    "scout",
    "team_builder",
    "evidence",
    "opening",
    "cross_exam",
    "rebuttal",
    "closing",
    "judge_review",
    "judge",
    "persist",
    "panel_builder",
    "answer",
    "revise",
    "converge",
    "advise",
    "chair",
]
TraceStatus = Literal["ok", "warning", "failed"]
ArtifactKind = Literal[
    "run_state",
    "scouts",
    "evidence",
    "claims",
    "turns",
    "scorecard",
    "summary",
    "models",
    "positions",
    "convergence",
    "lenses",
    "advice",
    "synthesis",
]


# --------------------------------------------------------------------- request


class DebateModelSelection(CamelModel):
    yes: str | None = Opt()
    no: str | None = Opt()
    quick: str | None = Opt()
    deep: str | None = Opt()
    judge: str | None = Opt()


class DebateDevOptions(CamelModel):
    live_apis: bool | None = Opt()


class ConsensusOptions(CamelModel):
    agent_count: int | None = Opt()
    rounds: int | None = Opt()
    convergence_threshold: Number | None = Opt()


class AdvisoryPanelOptions(CamelModel):
    lenses: list[PanelLensId] | None = Opt()


class DebateRequest(CamelModel):
    """The unvalidated request shape the engines accept (TS `DebateRequest`)."""

    subject: str
    context: str | None = Opt()
    mode: DebateMode | None = Opt()
    evidence: EvidenceMode | None = Opt()
    models: DebateModelSelection | None = Opt()
    council_size: CouncilSize | None = Opt()
    consensus: ConsensusOptions | None = Opt()
    panel: AdvisoryPanelOptions | None = Opt()
    dev_options: DebateDevOptions | None = Opt()


# ------------------------------------------------------------------ run parts


class HighStakesNotice(CamelModel):
    category: Literal["medical", "legal", "financial", "safety"]
    message: str


class DebateEvent(CamelModel):
    id: str
    debate_id: str
    run_id: str
    status: DebateStatus
    label: str
    detail: str
    created_at: str


class StanceScout(CamelModel):
    id: str
    name: str
    model: str
    lens: str
    side: PerspectiveSide
    thesis: str
    assumptions: list[str]
    strongest_arguments: list[str]


class DebateAgent(CamelModel):
    id: str
    name: str
    side: AdvocateSide
    model: str
    role: str
    thesis: str


class DebateJudge(CamelModel):
    id: str
    name: str
    model: str
    role: str


class DebateTeam(CamelModel):
    pro: list[DebateAgent]
    con: list[DebateAgent]
    judge: DebateJudge


class EvidenceSource(CamelModel):
    id: str
    title: str
    url: str
    publisher: str
    published_at: str | None = Opt()
    snippet: str
    quality: Literal["primary", "expert", "methodology", "context"]
    retrieved_via: Literal["brave", "mock", "tavily"]
    status: Literal["accepted", "needs_review", "rejected"]


class Claim(CamelModel):
    id: str
    side: PerspectiveSide
    text: str
    warrant: str
    evidence_source_ids: list[str]
    confidence: Number


class ArgumentNode(CamelModel):
    id: str
    kind: Literal["resolution", "claim", "evidence", "uncertainty", "summary"]
    side: PerspectiveSide
    label: str
    detail: str
    source_id: str | None = Opt()


class ArgumentEdge(CamelModel):
    id: str
    source: str
    target: str
    relation: Literal["supports", "challenges", "qualifies", "summarizes"]


class RoundTurn(CamelModel):
    id: str
    round: DebateRound
    agent_id: str
    agent_name: str
    side: PerspectiveSide
    content: str
    claim_ids: list[str]
    source_ids: list[str]
    created_at: str
    model: str | None = Opt()


class ScoreCategory(CamelModel):
    name: ScoreCategoryName
    pro: Number
    con: Number
    note: str


class Scorecard(CamelModel):
    recommendation: Recommendation
    confidence: Number
    categories: list[ScoreCategory]


class DebateSummary(CamelModel):
    headline: str
    recommendation: str
    strongest_pro: list[str]
    strongest_con: list[str]
    unresolved_uncertainties: list[str]
    what_would_change_mind: list[str]
    confidence: Number
    high_stakes_disclaimer: str | None = Opt()


class ModelCallAttempt(CamelModel):
    attempt: int
    mode: Literal["json_schema", "json_object"]
    status: Literal["ok", "failed"]
    duration_ms: Number
    message: str | None = Opt()


class ModelSnapshot(CamelModel):
    id: str
    provider: Literal["openai", "anthropic", "google", "openrouter", "local"]
    model: str
    role: str
    configured: bool
    latency_ms: Number | None = Opt()
    prompt_tokens: Number | None = Opt()
    completion_tokens: Number | None = Opt()
    estimated_cost_usd: Number | None = Opt()
    failure: str | None = Opt()
    attempts: list[ModelCallAttempt] | None = Opt()


class RunArtifact(CamelModel):
    id: str
    kind: ArtifactKind
    label: str
    record_count: int
    created_at: str


class ProductNote(CamelModel):
    id: str
    title: str
    mode: Literal["debate_showcase", "model_lab"]
    note: str
    priority: Literal["later", "research", "candidate"]


class FollowupExchange(CamelModel):
    id: str
    question: str
    answer: str
    created_at: str


class UserFeedback(CamelModel):
    id: str
    app: str
    message: str
    debate_id: str | None = Opt()
    page_path: str | None = Opt()
    user_agent: str | None = Opt()
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class RunTraceEntry(CamelModel):
    id: str
    step: TraceStep
    status: TraceStatus
    message: str
    at: str
    duration_ms: Number | None = Opt()


class PlaceholderInfo(CamelModel):
    """A step that fell back to deterministic filler. Its data MUST NOT be shown as a real answer."""

    requested_model: str
    reason: str


class TurnPlaceholders(CamelModel):
    opening: PlaceholderInfo | None = Opt()
    cross_examination: PlaceholderInfo | None = Opt()
    rebuttal: PlaceholderInfo | None = Opt()
    closing: PlaceholderInfo | None = Opt()
    judge_review: PlaceholderInfo | None = Opt()
    synthesis: PlaceholderInfo | None = Opt()

    def get(self, round_name: str) -> PlaceholderInfo | None:
        return getattr(self, round_name)


class RunPlaceholders(CamelModel):
    scouts: PlaceholderInfo | None = Opt()
    claims: PlaceholderInfo | None = Opt()
    turns: TurnPlaceholders | None = Opt()
    scorecard: PlaceholderInfo | None = Opt()
    summary: PlaceholderInfo | None = Opt()

    def turn(self, round_name: str) -> PlaceholderInfo | None:
        return self.turns.get(round_name) if self.turns else None

    def set_turn(self, round_name: str, placeholder: PlaceholderInfo) -> None:
        turns = self.turns.model_copy() if self.turns else TurnPlaceholders()
        setattr(turns, round_name, placeholder)
        self.turns = turns


class DebateRun(CamelModel):
    id: str
    debate_id: str
    status: DebateStatus
    started_at: str
    completed_at: str | None = Opt()
    council_size: CouncilSize | None = Opt()
    events: list[DebateEvent]
    scouts: list[StanceScout]
    teams: DebateTeam
    sources: list[EvidenceSource]
    claims: list[Claim]
    argument_nodes: list[ArgumentNode]
    argument_edges: list[ArgumentEdge]
    turns: list[RoundTurn]
    scorecard: Scorecard
    summary: DebateSummary
    model_snapshots: list[ModelSnapshot]
    artifact_manifest: list[RunArtifact]
    trace: list[RunTraceEntry]
    placeholders: RunPlaceholders | None = Opt()


class DebateRecord(CamelModel):
    id: str
    subject: str
    context: str | None = Opt()
    mode: DebateMode
    evidence: EvidenceMode
    status: DebateStatus
    resolution: str
    topic_kind: TopicKind
    high_stakes: HighStakesNotice | None
    created_at: str
    updated_at: str
    latest_run: DebateRun | None = Opt()
    product_notes: list[ProductNote]
    followups: list[FollowupExchange]


class FramedDebate(CamelModel):
    subject: str
    context: str | None = Opt()
    resolution: str
    topic_kind: TopicKind
    high_stakes: HighStakesNotice | None


# ---------------------------------------------------------------- run envelope


class HybridCouncilResult(CamelModel):
    mode: Literal["hybrid_council"] = "hybrid_council"
    council_size: CouncilSize | None = Opt()
    scouts: list[StanceScout]
    teams: DebateTeam
    claims: list[Claim]
    argument_nodes: list[ArgumentNode]
    argument_edges: list[ArgumentEdge]
    turns: list[RoundTurn]
    scorecard: Scorecard
    summary: DebateSummary


class ConsensusAgent(CamelModel):
    id: str
    name: str
    model: str
    lens: str


class ConsensusPosition(CamelModel):
    id: str
    agent_id: str
    agent_name: str
    round: int
    stance: ConsensusStance
    answer: str
    rationale: str
    confidence: Number
    changed_from_previous: bool
    source_ids: list[str]
    model: str | None = Opt()


class ConsensusRound(CamelModel):
    round: int
    positions: list[ConsensusPosition]
    spread: Number


class ConsensusConvergence(CamelModel):
    converged: bool
    final_answer: str
    agreement_level: Number
    range: str
    spread_by_round: list[Number]


class ConsensusHoldout(CamelModel):
    agent_id: str
    agent_name: str
    stance: ConsensusStance
    position: str
    reason: str


class ConsensusSummary(CamelModel):
    headline: str
    finding: str
    agreed: list[str]
    contested: list[str]
    unresolved_uncertainties: list[str]
    confidence: Number
    high_stakes_disclaimer: str | None = Opt()


class ConsensusResult(CamelModel):
    mode: Literal["consensus"] = "consensus"
    agents: list[ConsensusAgent]
    rounds: list[ConsensusRound]
    convergence: ConsensusConvergence
    holdouts: list[ConsensusHoldout]
    summary: ConsensusSummary


class PanelLens(CamelModel):
    id: PanelLensId
    name: str
    model: str
    brief: str


class PanelAdvice(CamelModel):
    id: str
    lens_id: PanelLensId
    lens_name: str
    recommendation: str
    reasoning: str
    key_risks: list[str]
    conditions: list[str]
    confidence: Number
    source_ids: list[str]
    model: str | None = Opt()


class PanelAgreement(CamelModel):
    point: str
    lens_ids: list[PanelLensId]


class PanelConflictPosition(CamelModel):
    lens_id: PanelLensId
    stance: str


class PanelConflict(CamelModel):
    point: str
    positions: list[PanelConflictPosition]


class PanelChairSynthesis(CamelModel):
    headline: str
    through_line: str
    agreements: list[PanelAgreement]
    conflicts: list[PanelConflict]
    decision_guidance: str
    confidence: Number
    high_stakes_disclaimer: str | None = Opt()


class AdvisoryPanelResult(CamelModel):
    mode: Literal["advisory_panel"] = "advisory_panel"
    lenses: list[PanelLens]
    advice: list[PanelAdvice]
    chair: PanelChairSynthesis


RunResult = Annotated[
    HybridCouncilResult | ConsensusResult | AdvisoryPanelResult,
    Field(discriminator="mode"),
]


class RunEnvelope(CamelModel):
    id: str
    debate_id: str
    status: DebateStatus
    started_at: str
    completed_at: str | None = Opt()
    events: list[DebateEvent]
    sources: list[EvidenceSource]
    model_snapshots: list[ModelSnapshot]
    artifact_manifest: list[RunArtifact]
    trace: list[RunTraceEntry]
    placeholders: RunPlaceholders | None = Opt()
    result: RunResult


def is_hybrid_council_run(run: RunEnvelope) -> bool:
    return run.result.mode == "hybrid_council"


def is_consensus_run(run: RunEnvelope) -> bool:
    return run.result.mode == "consensus"


def is_advisory_panel_run(run: RunEnvelope) -> bool:
    return run.result.mode == "advisory_panel"


# ----------------------------------------------------------------- live events


class StageEvent(CamelModel):
    kind: Literal["stage"] = "stage"
    status: DebateStatus


class FramedEvent(CamelModel):
    kind: Literal["framed"] = "framed"
    resolution: str
    topic_kind: TopicKind
    high_stakes: HighStakesNotice | None


class ScoutsEvent(CamelModel):
    kind: Literal["scouts"] = "scouts"
    scouts: list[StanceScout]
    placeholder: PlaceholderInfo | None = Opt()


class TeamsEvent(CamelModel):
    kind: Literal["teams"] = "teams"
    teams: DebateTeam


class SourcesEvent(CamelModel):
    kind: Literal["sources"] = "sources"
    sources: list[EvidenceSource]


class ClaimsEvent(CamelModel):
    kind: Literal["claims"] = "claims"
    claims: list[Claim]
    placeholder: PlaceholderInfo | None = Opt()


class ArgumentMapEvent(CamelModel):
    kind: Literal["argument_map"] = "argument_map"
    nodes: list[ArgumentNode]
    edges: list[ArgumentEdge]


class TurnsEvent(CamelModel):
    """Append completed turns. With streamTurns, a round can arrive in several events."""

    kind: Literal["turns"] = "turns"
    round: DebateRound
    turns: list[RoundTurn]
    placeholder: PlaceholderInfo | None = Opt()


class ScorecardEvent(CamelModel):
    kind: Literal["scorecard"] = "scorecard"
    scorecard: Scorecard
    placeholder: PlaceholderInfo | None = Opt()


class SummaryEvent(CamelModel):
    kind: Literal["summary"] = "summary"
    summary: DebateSummary
    placeholder: PlaceholderInfo | None = Opt()


class ModelSnapshotEvent(CamelModel):
    kind: Literal["model_snapshot"] = "model_snapshot"
    snapshot: ModelSnapshot


class CompleteEvent(CamelModel):
    kind: Literal["complete"] = "complete"
    run_id: str


class ErrorEvent(CamelModel):
    kind: Literal["error"] = "error"
    message: str


class ConsensusAgentsEvent(CamelModel):
    kind: Literal["agents"] = "agents"
    agents: list[ConsensusAgent]
    placeholder: PlaceholderInfo | None = Opt()


class ConsensusRoundEvent(CamelModel):
    kind: Literal["round"] = "round"
    round: ConsensusRound
    placeholder: PlaceholderInfo | None = Opt()


class ConsensusConvergenceEvent(CamelModel):
    kind: Literal["convergence"] = "convergence"
    convergence: ConsensusConvergence


class ConsensusSummaryEvent(CamelModel):
    kind: Literal["summary"] = "summary"
    summary: ConsensusSummary
    holdouts: list[ConsensusHoldout]
    placeholder: PlaceholderInfo | None = Opt()


class PanelLensesEvent(CamelModel):
    kind: Literal["lenses"] = "lenses"
    lenses: list[PanelLens]


class PanelAdviceEvent(CamelModel):
    kind: Literal["advice"] = "advice"
    advice: PanelAdvice
    placeholder: PlaceholderInfo | None = Opt()


class PanelChairEvent(CamelModel):
    kind: Literal["chair"] = "chair"
    chair: PanelChairSynthesis
    placeholder: PlaceholderInfo | None = Opt()


DebateLiveEvent = Union[
    StageEvent,
    FramedEvent,
    ScoutsEvent,
    TeamsEvent,
    SourcesEvent,
    ClaimsEvent,
    ArgumentMapEvent,
    TurnsEvent,
    ScorecardEvent,
    SummaryEvent,
    ModelSnapshotEvent,
    CompleteEvent,
    ErrorEvent,
]
ConsensusLiveEvent = Union[
    StageEvent,
    FramedEvent,
    ConsensusAgentsEvent,
    SourcesEvent,
    ConsensusRoundEvent,
    ConsensusConvergenceEvent,
    ConsensusSummaryEvent,
    ModelSnapshotEvent,
    CompleteEvent,
    ErrorEvent,
]
AdvisoryPanelLiveEvent = Union[
    StageEvent,
    FramedEvent,
    PanelLensesEvent,
    SourcesEvent,
    PanelAdviceEvent,
    PanelChairEvent,
    ModelSnapshotEvent,
    CompleteEvent,
    ErrorEvent,
]
LiveEvent = Union[DebateLiveEvent, ConsensusLiveEvent, AdvisoryPanelLiveEvent]
