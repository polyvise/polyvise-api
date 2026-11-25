"""Port of polyvise-core `tests/deliberation-modes.test.ts` and `consensus-long-answer.test.ts`."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

from polyvise_api.core.config import load_debate_runtime_config
from polyvise_api.core.consensus_engine import ConsensusExecutionOptions, modal_stance, run_consensus, spread_of
from polyvise_api.core.consensus_schema import ConsensusSummaryOutput
from polyvise_api.core.debate_engine import DebateExecutionOptions, run_hybrid_council_debate
from polyvise_api.core.dispatch import DeliberationOptions, run_deliberation, to_debate_run, to_run_envelope
from polyvise_api.core.llm import LlmRequest, LlmResult, MockLlmProvider
from polyvise_api.core.panel_engine import AdvisoryPanelExecutionOptions, run_advisory_panel
from polyvise_api.core.schema import DebateRequestInput
from polyvise_api.core.types import (
    DebateRequest,
    ModelSnapshot,
    is_advisory_panel_run,
    is_consensus_run,
    is_hybrid_council_run,
)

pytestmark = pytest.mark.anyio

CONFIG = load_debate_runtime_config().with_(
    enable_mock_llm=True, allow_deterministic_fallbacks=True, evidence_provider="mock"
)


class Scripted:
    """Scripted output per schema name; anything unscripted echoes the caller's fallback."""

    name = "scripted"
    configured = True

    def __init__(self, script: dict):
        self.script = script
        self.call = 0

    def model_for_role(self, role: str) -> str:
        return "scripted-model"

    async def generate_structured(self, request: LlmRequest) -> LlmResult:
        self.call += 1
        handler = self.script.get(request.schema_name)
        data = handler(request) if handler else request.fallback
        return LlmResult(
            data=data,
            snapshot=ModelSnapshot(
                id=f"scripted-{request.schema_name}-{self.call}",
                provider="local",
                model="scripted-model",
                role=request.role,
                configured=True,
            ),
        )


def position(agent_id: str, agent_name: str, stance: str) -> dict:
    return {
        "agentId": agent_id,
        "agentName": agent_name,
        "stance": stance,
        "answer": f"{agent_name} answer",
        "rationale": f"{agent_name} rationale",
        "confidence": 0.6,
        "sourceIds": [],
    }


THREE_AGENTS = {
    "agents": [{"name": "Alpha", "lens": "data"}, {"name": "Beta", "lens": "risk"}, {"name": "Gamma", "lens": "cost"}]
}


def consensus_options(provider) -> ConsensusExecutionOptions:
    return ConsensusExecutionOptions(provider=provider, config=CONFIG)


class TestConsensusSpread:
    def test_zero_spread_when_every_agent_agrees(self):
        assert spread_of([{"stance": "agree"}] * 3) == 0

    def test_full_spread_when_split_between_extremes(self):
        assert spread_of([{"stance": "strongly_agree"}, {"stance": "strongly_disagree"}]) == 1

    def test_lone_position_counts_as_agreement(self):
        assert spread_of([{"stance": "disagree"}]) == 0

    def test_grows_as_the_panel_spreads_out(self):
        tight = spread_of([{"stance": "agree"}, {"stance": "strongly_agree"}])
        wide = spread_of([{"stance": "agree"}, {"stance": "strongly_disagree"}])
        assert tight > 0
        assert wide > tight


class TestModalStance:
    def test_picks_the_most_common_stance(self):
        assert modal_stance([{"stance": "agree"}, {"stance": "agree"}, {"stance": "disagree"}]) == "agree"

    def test_breaks_a_three_way_tie_toward_the_mean(self):
        assert modal_stance([{"stance": "strongly_agree"}, {"stance": "agree"}, {"stance": "disagree"}]) == "agree"


class TestConsensusRuns:
    async def test_runs_every_agent_through_every_round(self):
        run = await run_consensus(
            "debate_consensus",
            DebateRequest(
                subject="Should we move billing off a single vendor?",
                mode="consensus",
                consensus={"agentCount": 4, "rounds": 3},
            ),
            None,
            consensus_options(MockLlmProvider()),
        )
        assert run.result.mode == "consensus"
        assert len(run.result.agents) == 4
        assert len(run.result.rounds) == 3
        assert all(len(r.positions) == 4 for r in run.result.rounds)
        assert len(run.result.convergence.spread_by_round) == 3
        assert run.status == "complete"

    async def test_clamps_agent_count_and_rounds(self):
        run = await run_consensus(
            "debate_clamp",
            DebateRequest(
                subject="Should we ship on Friday?", mode="consensus", consensus={"agentCount": 99, "rounds": 99}
            ),
            None,
            consensus_options(MockLlmProvider()),
        )
        assert len(run.result.agents) == 7
        assert len(run.result.rounds) == 5

    async def test_derives_movement_from_the_stance(self):
        state = {"round": 0}

        def positions(request):
            agent = request.fallback["positions"][0]
            state["round"] += 1
            first_round = state["round"] <= 3
            stance = "neutral" if first_round or agent["agentName"] == "Gamma" else "agree"
            return {"positions": [position(agent["agentId"], agent["agentName"], stance)]}

        provider = Scripted({"consensusPanelOutput": lambda _r: THREE_AGENTS, "consensusPositionOutput": positions})
        run = await run_consensus(
            "debate_movement",
            DebateRequest(
                subject="Should we adopt a four-day week?", mode="consensus", consensus={"agentCount": 3, "rounds": 2}
            ),
            None,
            consensus_options(provider),
        )
        first, second = run.result.rounds
        assert all(p.changed_from_previous is False for p in first.positions)
        assert sorted(p.agent_name for p in second.positions if p.changed_from_previous) == ["Alpha", "Beta"]

    async def test_reports_the_dissenter_as_a_holdout_and_ignores_invented_ones(self):
        probe = await run_consensus(
            "debate_probe",
            DebateRequest(
                subject="Should we outsource support?", mode="consensus", consensus={"agentCount": 3, "rounds": 2}
            ),
            None,
            consensus_options(Scripted({"consensusPanelOutput": lambda _r: THREE_AGENTS})),
        )
        gamma = next(a for a in probe.result.agents if a.name == "Gamma").id

        def positions(request):
            agent = request.fallback["positions"][0]
            return {
                "positions": [
                    position(
                        agent["agentId"],
                        agent["agentName"],
                        "strongly_disagree" if agent["agentName"] == "Gamma" else "agree",
                    )
                ]
            }

        def summary(request):
            return {
                **request.fallback,
                "headline": "Panel mostly agreed.",
                "finding": "Two of three agents agreed.",
                "finalAnswer": "Proceed with conditions.",
                "range": "agree to strongly disagree",
                "agreed": ["Cost is manageable"],
                "contested": ["Risk tolerance"],
                "unresolvedUncertainties": [],
                "holdoutReasons": [
                    {"agentId": gamma, "reason": "Cost exposure is unacceptable."},
                    {"agentId": "agent_invented", "reason": "Never sat on this panel."},
                ],
                "confidence": 70,
            }

        provider = Scripted(
            {
                "consensusPanelOutput": lambda _r: THREE_AGENTS,
                "consensusPositionOutput": positions,
                "consensusSummaryOutput": summary,
            }
        )
        run = await run_consensus(
            "debate_holdout",
            DebateRequest(
                subject="Should we outsource support?", mode="consensus", consensus={"agentCount": 3, "rounds": 2}
            ),
            None,
            consensus_options(provider),
        )
        assert len(run.result.holdouts) == 1
        assert run.result.holdouts[0].agent_name == "Gamma"
        assert run.result.holdouts[0].stance == "strongly_disagree"
        assert run.result.convergence.converged is False

    async def test_counts_a_unanimous_panel_as_converged(self):
        run = await run_consensus(
            "debate_converged",
            DebateRequest(
                subject="Should we keep daily backups?", mode="consensus", consensus={"agentCount": 3, "rounds": 2}
            ),
            None,
            consensus_options(MockLlmProvider()),
        )
        assert run.result.convergence.converged is True
        assert run.result.convergence.agreement_level == 1
        assert run.result.holdouts == []


class TestAdvisoryPanelRuns:
    async def test_seats_all_four_lenses_and_collects_advice_from_each(self):
        run = await run_advisory_panel(
            "debate_panel",
            DebateRequest(subject="Should we rebuild the billing service?", mode="advisory_panel"),
            None,
            AdvisoryPanelExecutionOptions(provider=MockLlmProvider(), config=CONFIG),
        )
        assert run.result.mode == "advisory_panel"
        assert [lens.id for lens in run.result.lenses] == ["economist", "ethicist", "operator", "skeptic"]
        assert [a.lens_id for a in run.result.advice] == ["economist", "ethicist", "operator", "skeptic"]

    async def test_asks_every_lens_at_once_and_keeps_lens_order(self):
        in_flight = {"now": 0, "peak": 0}
        all_asked = asyncio.Event()

        class Concurrent(Scripted):
            async def generate_structured(self, request: LlmRequest) -> LlmResult:
                if request.schema_name != "panelAdviceOutput":
                    return await super().generate_structured(request)
                in_flight["now"] += 1
                in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
                arrival = in_flight["now"]
                if arrival == 4:
                    all_asked.set()
                # A serial loop would never reach four callers and would time out here.
                await asyncio.wait_for(all_asked.wait(), 1)
                # Finish in reverse arrival order.
                await asyncio.sleep((4 - arrival) * 0.01)
                in_flight["now"] -= 1
                return await super().generate_structured(request)

        emitted: list[str] = []
        run = await run_advisory_panel(
            "debate_panel_concurrent",
            DebateRequest(subject="Should we rebuild the billing service?", mode="advisory_panel"),
            None,
            AdvisoryPanelExecutionOptions(
                provider=Concurrent({}),
                config=CONFIG,
                emit=lambda event: emitted.append(event.advice.lens_id) if event.kind == "advice" else None,
            ),
        )
        assert in_flight["peak"] == 4
        assert emitted == ["skeptic", "operator", "ethicist", "economist"]
        assert [a.lens_id for a in run.result.advice] == ["economist", "ethicist", "operator", "skeptic"]

    async def test_honours_a_custom_lens_selection_and_drops_repeats(self):
        run = await run_advisory_panel(
            "debate_panel_custom",
            DebateRequest(
                subject="Should we rebuild the billing service?",
                mode="advisory_panel",
                panel={"lenses": ["skeptic", "economist", "skeptic"]},
            ),
            None,
            AdvisoryPanelExecutionOptions(provider=MockLlmProvider(), config=CONFIG),
        )
        assert [lens.id for lens in run.result.lenses] == ["skeptic", "economist"]
        assert len(run.result.advice) == 2

    async def test_drops_chair_findings_attributed_to_unseated_lenses(self):
        def chair(request):
            return {
                **request.fallback,
                "headline": "Split panel.",
                "throughLine": "Two lenses advised.",
                "agreements": [
                    {"point": "Cost is the binding constraint", "lensIds": ["economist", "skeptic"]},
                    {"point": "Fairness is settled", "lensIds": ["economist", "ethicist"]},
                ],
                "conflicts": [
                    {
                        "point": "Timeline",
                        "positions": [
                            {"lensId": "economist", "stance": "Move now"},
                            {"lensId": "operator", "stance": "Not seated"},
                        ],
                    }
                ],
                "decisionGuidance": "Decide on cost.",
                "confidence": 60,
            }

        run = await run_advisory_panel(
            "debate_panel_filter",
            DebateRequest(
                subject="Should we rebuild the billing service?",
                mode="advisory_panel",
                panel={"lenses": ["economist", "skeptic"]},
            ),
            None,
            AdvisoryPanelExecutionOptions(provider=Scripted({"panelChairOutput": chair}), config=CONFIG),
        )
        assert len(run.result.chair.agreements) == 1
        assert run.result.chair.agreements[0].lens_ids == ["economist", "skeptic"]
        assert run.result.chair.conflicts == []


class TestModeDispatch:
    async def test_routes_each_mode_to_its_own_engine(self):
        consensus = await run_deliberation(
            "debate_dispatch_consensus",
            DebateRequest(
                subject="Should we move billing off a single vendor?",
                mode="consensus",
                consensus={"agentCount": 3, "rounds": 2},
            ),
            None,
            DeliberationOptions(consensus=ConsensusExecutionOptions(provider=MockLlmProvider(), config=CONFIG)),
        )
        panel = await run_deliberation(
            "debate_dispatch_panel",
            DebateRequest(subject="Should we move billing off a single vendor?", mode="advisory_panel"),
            None,
            DeliberationOptions(
                advisory_panel=AdvisoryPanelExecutionOptions(provider=MockLlmProvider(), config=CONFIG)
            ),
        )
        debate = await run_deliberation(
            "debate_dispatch_debate",
            DebateRequest(subject="Should we move billing off a single vendor?"),
            None,
            DeliberationOptions(hybrid_council=DebateExecutionOptions(provider=MockLlmProvider(), config=CONFIG)),
        )
        assert is_consensus_run(consensus)
        assert is_advisory_panel_run(panel)
        assert is_hybrid_council_run(debate)

    async def test_round_trips_a_debate_run_through_the_envelope(self):
        original = await run_hybrid_council_debate(
            "debate_roundtrip",
            DebateRequest(subject="Should we move billing off a single vendor?"),
            None,
            DebateExecutionOptions(provider=MockLlmProvider(), config=CONFIG),
        )
        assert to_debate_run(to_run_envelope(original)) == original
        assert to_debate_run(to_run_envelope(original)).dump() == original.dump()


class TestModeRequestSchema:
    def test_still_defaults_to_hybrid_council(self):
        assert DebateRequestInput.model_validate({"subject": "Should we ship on Friday?"}).mode == "hybrid_council"

    def test_accepts_the_new_modes_and_their_options(self):
        consensus = DebateRequestInput.model_validate(
            {"subject": "Should we ship on Friday?", "mode": "consensus", "consensus": {"agentCount": 4, "rounds": 2}}
        )
        panel = DebateRequestInput.model_validate(
            {
                "subject": "Should we ship on Friday?",
                "mode": "advisory_panel",
                "panel": {"lenses": ["economist", "skeptic"]},
            }
        )
        assert consensus.mode == "consensus"
        assert consensus.consensus.agent_count == 4
        assert panel.panel.lenses == ["economist", "skeptic"]

    def test_rejects_an_out_of_range_agent_count(self):
        with pytest.raises(ValidationError):
            DebateRequestInput.model_validate(
                {"subject": "Should we ship on Friday?", "mode": "consensus", "consensus": {"agentCount": 99}}
            )


# ------------------------------------------------- consensus-long-answer.test.ts


async def test_reaches_the_summary_model_with_long_answers_and_preserves_them():
    answer = "Reliable service and replacement funding must be secured. " * 30
    long_summary = "Preserve service quality, funding, and access across all neighborhoods. " * 12
    seen = {"summary": False}

    class LongAnswers(MockLlmProvider):
        async def generate_structured(self, request):
            response = await super().generate_structured(request)
            if request.schema_name == "consensusPositionOutput":
                for p in response.data["positions"]:
                    p["answer"] = answer
            if request.schema_name == "consensusSummaryOutput":
                seen["summary"] = True
                assert len(response.data["finalAnswer"]) <= 400
                response.data.update(
                    {
                        "headline": long_summary,
                        "finding": long_summary,
                        "finalAnswer": long_summary,
                        "range": long_summary,
                    }
                )
            return response

    run = await run_consensus(
        "long-answer-regression",
        DebateRequest(
            subject="Should cities make public transit free?",
            mode="consensus",
            consensus={"agentCount": 3, "rounds": 2},
        ),
        None,
        ConsensusExecutionOptions(provider=LongAnswers(), config=CONFIG),
    )
    assert seen["summary"]
    assert run.status == "complete"
    assert run.result.rounds[-1].positions[0].answer == answer
    assert run.result.convergence.final_answer == long_summary
    assert run.result.convergence.range == long_summary
    assert run.result.summary.finding == long_summary
    assert run.result.summary.headline == long_summary


def test_still_rejects_missing_or_incorrectly_typed_summary_fields():
    valid = {"headline": "Summary", "finding": "Finding", "finalAnswer": "Answer", "range": "Range"}
    ConsensusSummaryOutput.model_validate(valid)
    for broken in (
        {**valid, "finding": ""},
        {**valid, "range": 42},
        {k: v for k, v in valid.items() if k != "finalAnswer"},
    ):
        with pytest.raises(ValidationError):
            ConsensusSummaryOutput.model_validate(broken)
