"""Python port of `@polyvise/core` (v0.4.2-preview.4).

Framework-neutral: nothing in this package knows about HTTP. The FastAPI
service in `polyvise_api.api` is one consumer of it.
"""

from .checkpoint import DebateCheckpoint, RunCheckpoint, RunCheckpointJournal
from .config import (
    DebateRuntimeConfig,
    load_debate_runtime_config,
    model_options_from_config,
    model_roster_from_config,
)
from .consensus_engine import ConsensusExecutionOptions, modal_stance, run_consensus, spread_of
from .debate_engine import (
    DebateExecutionOptions,
    frame_debate_request,
    product_notes,
    run_hybrid_council_debate,
)
from .dispatch import DeliberationOptions, run_deliberation, to_debate_run, to_run_envelope
from .execution import generate_structured
from .llm import (
    LlmProvider,
    LlmProviderFailure,
    LlmRequest,
    LlmResult,
    MockLlmProvider,
    OpenRouterLlmProvider,
    create_default_llm_provider,
)
from .panel_engine import AdvisoryPanelExecutionOptions, run_advisory_panel
from .schema import parse_debate_request
from .search import collect_evidence, collect_evidence_with_diagnostics, normalize_sources
from .topic import classify_topic, detect_high_stakes, frame_resolution

__all__ = [
    "AdvisoryPanelExecutionOptions",
    "ConsensusExecutionOptions",
    "DebateCheckpoint",
    "DebateExecutionOptions",
    "DebateRuntimeConfig",
    "DeliberationOptions",
    "LlmProvider",
    "LlmProviderFailure",
    "LlmRequest",
    "LlmResult",
    "MockLlmProvider",
    "OpenRouterLlmProvider",
    "RunCheckpoint",
    "RunCheckpointJournal",
    "classify_topic",
    "collect_evidence",
    "collect_evidence_with_diagnostics",
    "create_default_llm_provider",
    "detect_high_stakes",
    "frame_debate_request",
    "frame_resolution",
    "generate_structured",
    "load_debate_runtime_config",
    "modal_stance",
    "model_options_from_config",
    "model_roster_from_config",
    "normalize_sources",
    "parse_debate_request",
    "product_notes",
    "run_advisory_panel",
    "run_consensus",
    "run_deliberation",
    "run_hybrid_council_debate",
    "spread_of",
    "to_debate_run",
    "to_run_envelope",
]
