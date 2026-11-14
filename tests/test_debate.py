"""Port of polyvise-core `tests/debate.test.ts`."""

from __future__ import annotations

import json
import re

import pytest
from pydantic import ValidationError

from helpers import FakeHttp, error_response, reply
from polyvise_api.core.config import load_debate_runtime_config, model_options_from_config
from polyvise_api.core.debate_engine import DebateExecutionOptions, frame_debate_request, run_hybrid_council_debate
from polyvise_api.core.llm import (
    LlmProviderFailure,
    LlmRequest,
    LlmResult,
    MockLlmProvider,
    OpenRouterLlmProvider,
    create_default_llm_provider,
)
from polyvise_api.core.schema import DebateRequestInput, parse_debate_request
from polyvise_api.core.search import normalize_sources
from polyvise_api.core.topic import classify_topic, detect_high_stakes, frame_resolution
from polyvise_api.core.types import DebateRequest, EvidenceSource, ModelSnapshot

pytestmark = pytest.mark.anyio


def req(**kwargs) -> DebateRequest:
    return DebateRequest(**kwargs)


async def run(debate_id: str, provider=None, config=None, **request):
    return await run_hybrid_council_debate(
        debate_id, req(**request), None, DebateExecutionOptions(provider=provider, config=config)
    )


# ------------------------------------------------------------- topic framing


class TestTopicFraming:
    def test_classifies_personal_and_organizational_decisions(self):
        assert classify_topic("Should my company adopt AI customer support this year?") == "decision"

    def test_frames_direct_should_questions_as_neutral_resolutions(self):
        assert (
            frame_resolution("Should schools allow phones during the day?", "policy")
            == "Should schools allow phones during the day?"
        )

    def test_strips_formal_resolved_prefixes(self):
        assert frame_resolution("Resolved: Should homework be banned?", "policy") == "Should homework be banned?"

    def test_frames_comparative_is_questions_as_comparison_resolutions(self):
        subject = "Is Carl Jung's work more influential than Sigmund Freud's?"
        assert classify_topic(subject) == "comparison"
        assert frame_resolution(subject, "comparison") == "Carl Jung's work is more influential than Sigmund Freud's."

    def test_keeps_direct_evidence_questions_out_of_decision_framing(self):
        subject = "Is Trump a corrupt president?"
        assert classify_topic(subject) == "empirical"
        assert frame_resolution(subject, "empirical") == "Is Trump a corrupt president?"

    def test_preserves_open_ended_subjects_for_non_debate_modes(self):
        framed = frame_debate_request(
            req(subject="How should a 20-person company introduce AI into customer support?", mode="advisory_panel")
        )
        assert framed.resolution == "How should a 20-person company introduce AI into customer support?"

    def test_flags_high_stakes_topics(self):
        assert detect_high_stakes("Should I change my medication dose?").category == "medical"
        assert detect_high_stakes("Should I invest my retirement portfolio in a single stock?").category == "financial"


def test_deduplicates_sources_by_url_and_trims_fields():
    sources = [
        EvidenceSource(
            id="a",
            title=" Source A ",
            url="https://example.com/report/",
            publisher=" Example ",
            snippet=" Snippet ",
            quality="expert",
            retrieved_via="mock",
            status="accepted",
        ),
        EvidenceSource(
            id="b",
            title="Source A Duplicate",
            url="https://example.com/report",
            publisher="Example",
            snippet="Duplicate",
            quality="expert",
            retrieved_via="mock",
            status="accepted",
        ),
    ]
    assert len(normalize_sources(sources)) == 1
    assert normalize_sources(sources)[0].title == "Source A"


# ------------------------------------------------------------ request schema


class TestRequestSchema:
    def test_rejects_underspecified_subjects(self):
        with pytest.raises(ValidationError):
            parse_debate_request({"subject": "AI"})

    def test_defaults_to_the_v1_debate_settings(self):
        parsed = DebateRequestInput.model_validate({"subject": "Should cities ban private cars downtown?"})
        assert parsed.mode == "hybrid_council"
        assert parsed.evidence == "cited"

    def test_accepts_role_specific_model_selections(self):
        parsed = parse_debate_request(
            {
                "subject": "Should schools have longer recess?",
                "models": {
                    "yes": "openai/gpt-4o-mini",
                    "no": "anthropic/claude-3.5-haiku",
                    "judge": "google/gemini-flash-1.5",
                },
            }
        )
        assert parsed.models.yes == "openai/gpt-4o-mini"
        assert parsed.models.no == "anthropic/claude-3.5-haiku"

    def test_accepts_development_only_live_api_preferences(self):
        parsed = parse_debate_request(
            {"subject": "Should schools have longer recess?", "devOptions": {"liveApis": True}}
        )
        assert parsed.dev_options.live_apis is True


# ---------------------------------------------------------- provider selection


class TestLlmProviderSelection:
    def test_keeps_deterministic_mock_mode_as_the_default(self):
        config = load_debate_runtime_config({})
        assert config.enable_mock_llm is True
        assert isinstance(create_default_llm_provider(config), MockLlmProvider)

    def test_uses_openrouter_when_mock_mode_is_explicitly_disabled(self):
        config = load_debate_runtime_config(
            {"POLYVISE_ENABLE_MOCK_LLM": "false", "POLYVISE_QUICK_MODEL": "openai/gpt-4o-mini"}
        )
        assert config.enable_mock_llm is False
        assert isinstance(create_default_llm_provider(config), OpenRouterLlmProvider)

    async def test_records_openrouter_attempt_timings_across_retries(self):
        fake = FakeHttp(
            [
                error_response(429, "rate limited"),
                reply('{"ok":true}', usage={"prompt_tokens": 10, "completion_tokens": 3, "cost": 0.0001}),
            ]
        )
        config = load_debate_runtime_config(
            {
                "POLYVISE_ENABLE_MOCK_LLM": "false",
                "POLYVISE_YES_MODEL": "openai/gpt-4o-mini",
                "POLYVISE_LLM_MAX_ATTEMPTS": "2",
                "POLYVISE_API_RETRY_BASE_DELAY_MS": "1",
            }
        )
        provider = OpenRouterLlmProvider(config, "test-openrouter-key", transport=fake.transport)
        result = await provider.generate_structured(
            LlmRequest(
                role="pro advocate claim builder",
                schema_name="testSchema",
                prompt='{"ok":true}',
                json_schema={"type": "object"},
                session_id="run_test-session",
            )
        )
        assert result.data == {"ok": True}
        assert str(fake.requests[0].url) == "https://openrouter.ai/api/v1/chat/completions"
        assert '"session_id":"run_test-session"' in fake.requests[0].content.decode()
        assert [a.status for a in result.snapshot.attempts] == ["failed", "ok"]
        assert [a.mode for a in result.snapshot.attempts] == ["json_object", "json_object"]
        assert result.snapshot.latency_ms >= sum(a.duration_ms for a in result.snapshot.attempts)

    def test_builds_curated_model_options_from_configured_defaults(self):
        config = load_debate_runtime_config(
            {
                "POLYVISE_YES_MODEL": "openai/gpt-4o-mini",
                "POLYVISE_NO_MODEL": "anthropic/claude-3.5-haiku",
                "POLYVISE_JUDGE_MODEL": "google/gemini-flash-1.5",
                "POLYVISE_OPENROUTER_MODEL_OPTIONS": "openai/gpt-4o-mini,google/gemini-flash-1.5",
            }
        )
        options = model_options_from_config(config)
        assert options["defaults"] == {
            "yes": "openai/gpt-4o-mini",
            "no": "anthropic/claude-3.5-haiku",
            "judge": "google/gemini-flash-1.5",
        }
        assert "anthropic/claude-3.5-haiku" in [o["id"] for o in options["options"]]

    def test_uses_the_configured_default_model_lineup(self):
        assert model_options_from_config(load_debate_runtime_config({}))["defaults"] == {
            "yes": "google/gemini-2.5-flash",
            "no": "google/gemini-2.5-flash",
            "judge": "openai/gpt-4.1",
        }

    def test_keeps_multiple_selectable_models_when_all_role_defaults_match(self):
        config = load_debate_runtime_config(
            {
                "POLYVISE_YES_MODEL": "openai/gpt-4o-mini",
                "POLYVISE_NO_MODEL": "openai/gpt-4o-mini",
                "POLYVISE_JUDGE_MODEL": "openai/gpt-4o-mini",
            }
        )
        ids = [o["id"] for o in model_options_from_config(config)["options"]]
        for present in ["openai/gpt-4o-mini", "openai/gpt-4.1", "google/gemini-2.5-flash", "anthropic/claude-opus-4.8"]:
            assert present in ids
        for absent in [
            "anthropic/claude-sonnet-5",
            "google/gemini-3.5-flash",
            "moonshotai/kimi-k3",
            "google/gemini-2.5-pro",
            "anthropic/claude-3.5-sonnet",
        ]:
            assert absent not in ids
        assert len(ids) > 1


# ------------------------------------------------------- hybrid council engine


class OverridingProvider(MockLlmProvider):
    """Base for tests that rewrite one schema's mock output."""

    def rewrite(self, request: LlmRequest, data):
        return data

    async def generate_structured(self, request: LlmRequest) -> LlmResult:
        result = await super().generate_structured(request)
        return LlmResult(data=self.rewrite(request, result.data), snapshot=result.snapshot)


PRO_TURN_SAFEGUARDS = (
    "Schools could implement safeguards similar to therapy dog programs, and pets can still help kids feel motivated."
)


class TestHybridCouncilEngine:
    async def test_does_not_multiply_provider_retries_at_the_workflow_layer(self):
        class FailingProvider(MockLlmProvider):
            calls = 0

            async def generate_structured(self, request: LlmRequest) -> LlmResult:
                self.calls += 1
                raise LlmProviderFailure(
                    "provider attempts exhausted",
                    ModelSnapshot(
                        id="failed-provider",
                        provider="openrouter",
                        model="moonshotai/kimi-k3",
                        role=request.role,
                        configured=True,
                        failure="provider attempts exhausted",
                    ),
                )

        provider = FailingProvider()
        config = load_debate_runtime_config(
            {
                "POLYVISE_ENABLE_MOCK_LLM": "false",
                "POLYVISE_LLM_MAX_ATTEMPTS": "3",
                "POLYVISE_ALLOW_DETERMINISTIC_FALLBACKS": "false",
            }
        )
        with pytest.raises(LlmProviderFailure):
            await run("debate_no_compounded_retries", provider, config, subject="Should schools have longer recess?")
        assert provider.calls == 1

    async def test_produces_a_complete_cited_debate_run(self):
        result = await run("debate_test", subject="Should a small company adopt AI customer support this year?")
        assert result.status == "complete"
        assert len(result.scouts) == 5
        assert len(result.teams.pro) == 2
        assert len(result.teams.con) == 2
        assert len(result.sources) >= 2
        assert len([c for c in result.claims if c.side == "pro"]) == 3
        assert len([c for c in result.claims if c.side == "con"]) == 3
        assert "cross_examination" in [t.round for t in result.turns]
        assert len(result.summary.what_would_change_mind) > 0
        assert [e.step for e in result.trace] == [
            "frame",
            "scout",
            "team_builder",
            "evidence",
            "opening",
            "opening",
            "cross_exam",
            "rebuttal",
            "judge_review",
            "rebuttal",
            "judge",
            "persist",
        ]
        assert any(s.id == "mock-claim-builder" for s in result.model_snapshots)
        assert "claims" in [a.kind for a in result.artifact_manifest]

    async def test_collapses_to_a_single_pro_and_con_agent_when_council_size_is_duo(self):
        result = await run("debate_duo_test", subject="Should schools have longer recess for kids?", council_size="duo")
        assert result.status == "complete"
        assert len(result.teams.pro) == 1
        assert len(result.teams.con) == 1
        pro_id, con_id = result.teams.pro[0].id, result.teams.con[0].id
        for round_name in ["opening", "cross_examination", "rebuttal", "closing"]:
            turns = [t for t in result.turns if t.round == round_name]
            pro = next((t for t in turns if t.side == "pro"), None)
            con = next((t for t in turns if t.side == "con"), None)
            assert pro is not None, f"pro turn missing for {round_name}"
            assert con is not None, f"con turn missing for {round_name}"
            assert pro.agent_id == pro_id
            assert con.agent_id == con_id

    async def test_uses_role_specific_models_for_duo_debates(self):
        result = await run(
            "debate_duo_models_test",
            subject="Should schools have longer recess for kids?",
            council_size="duo",
            models={"yes": "openai/yes-model", "no": "anthropic/no-model", "judge": "google/judge-model"},
        )
        assert result.teams.pro[0].model == "openai/yes-model"
        assert result.teams.con[0].model == "anthropic/no-model"
        assert "google/judge-model" in result.teams.judge.model
        assert any(s.id == "polyvise-yes" and s.model == "openai/yes-model" for s in result.model_snapshots)
        assert any(s.id == "polyvise-no" and s.model == "anthropic/no-model" for s in result.model_snapshots)

    async def test_can_produce_a_scoped_no_fallback_verdict_for_kids_voting(self):
        result = await run("debate_no_verdict_test", subject="Should kids be allowed to vote?", council_size="duo")
        assert result.scorecard.recommendation in ("conditional_no", "lean_no")
        text = " ".join(
            [
                result.summary.headline,
                result.summary.recommendation,
                *result.summary.unresolved_uncertainties,
                *result.summary.what_would_change_mind,
            ]
        )
        assert re.search(r"older teens|16- and 17-year-olds|all children", text, re.I)
        assert re.search(r"local elections|national political elections|election type", text, re.I)

    async def test_does_not_give_broad_pets_at_school_policies_a_confident_yes_without_safeguards(self):
        class OverconfidentPetsJudge(OverridingProvider):
            def rewrite(self, request, data):
                if request.schema_name == "claimOutput":
                    side = "con" if "con advocate" in request.role.lower() else "pro"
                    if side == "pro":
                        return {
                            "claims": [
                                {
                                    "side": "pro",
                                    "text": "Pets can provide emotional support and help students feel motivated in school.",
                                    "warrant": "Feeling good can make learning more enjoyable.",
                                    "evidenceSourceIds": [],
                                    "confidence": 0.74,
                                },
                                {
                                    "side": "pro",
                                    "text": "Pets can teach responsibility and make school feel happier.",
                                    "warrant": "Students may engage more when school feels warm and fun.",
                                    "evidenceSourceIds": [],
                                    "confidence": 0.7,
                                },
                            ]
                        }
                    return {
                        "claims": [
                            {
                                "side": "con",
                                "text": "Broadly allowing pets in school creates allergy, hygiene, supervision, food-service, and distraction risks.",
                                "warrant": "Schools need rules that work for all students, not only students who like pets.",
                                "evidenceSourceIds": [],
                                "confidence": 0.82,
                            },
                            {
                                "side": "con",
                                "text": "Pets at school can create fear, bites, liability, and unequal access for students with allergies or phobias.",
                                "warrant": "A school-wide rule has to work safely for every classroom and family.",
                                "evidenceSourceIds": [],
                                "confidence": 0.8,
                            },
                        ]
                    }
                if request.schema_name == "judgeScorecardOutput":
                    return {
                        "recommendation": "lean_yes",
                        "confidence": 0.7,
                        "categories": [
                            {"name": "evidence", "pro": 7, "con": 6, "note": "Pets may help some students."},
                            {"name": "practicality", "pro": 7, "con": 6, "note": "Schools could try it."},
                            {"name": "risk", "pro": 7, "con": 6, "note": "Risks exist but benefits sound good."},
                            {"name": "fairness", "pro": 7, "con": 6, "note": "Many students like pets."},
                            {"name": "reversibility", "pro": 7, "con": 6, "note": "Rules could change."},
                        ],
                    }
                if request.schema_name == "debateTurnOutput" and "pro advocate" in request.role.lower():
                    return {**data, "turns": [{**t, "content": PRO_TURN_SAFEGUARDS} for t in data["turns"]]}
                return data

        result = await run(
            "debate_pets_school_judge_test",
            OverconfidentPetsJudge(),
            subject="Should pets be allowed at school?",
            council_size="duo",
        )
        assert result.scorecard.recommendation == "conditional_no"
        assert result.scorecard.confidence <= 0.6
        assert "pets-at-school" in next(c for c in result.scorecard.categories if c.name == "risk").note

    async def test_turns_broad_pets_at_school_near_ties_into_conditional_no(self):
        class MixedPetsJudge(OverridingProvider):
            def rewrite(self, request, data):
                if request.schema_name == "claimOutput":
                    side = "con" if "con advocate" in request.role.lower() else "pro"
                    if side == "pro":
                        return {
                            "claims": [
                                {
                                    "side": "pro",
                                    "text": "Pets can make students feel happier and more motivated at school.",
                                    "warrant": "Better feelings can support engagement.",
                                    "evidenceSourceIds": [],
                                    "confidence": 0.73,
                                }
                            ]
                        }
                    return {
                        "claims": [
                            {
                                "side": "con",
                                "text": "Pets at school create allergy, hygiene, supervision, food-service, liability, fear, and distraction risks.",
                                "warrant": "A broad school policy has to work safely for all classrooms.",
                                "evidenceSourceIds": [],
                                "confidence": 0.78,
                            }
                        ]
                    }
                if request.schema_name == "judgeScorecardOutput":
                    return {
                        "recommendation": "mixed",
                        "confidence": 0.64,
                        "categories": [
                            {"name": n, "pro": 7, "con": 7, "note": note}
                            for n, note in [
                                ("evidence", "Both sides have some evidence."),
                                ("practicality", "Implementation is uncertain."),
                                ("risk", "Risks are present."),
                                ("fairness", "Students differ."),
                                ("reversibility", "Rules could change."),
                            ]
                        ],
                    }
                if request.schema_name == "debateTurnOutput" and "pro advocate" in request.role.lower():
                    return {**data, "turns": [{**t, "content": PRO_TURN_SAFEGUARDS} for t in data["turns"]]}
                return data

        # One claim per batch is below claimOutput's minimum of two, so (as in
        # the TS suite) those batches fall back while the judge stays scripted.
        result = await run(
            "debate_pets_school_mixed_test",
            MixedPetsJudge(),
            subject="Should pets be allowed at school?",
            council_size="duo",
        )
        assert result.scorecard.recommendation == "conditional_no"
        assert 0.62 <= result.scorecard.confidence <= 0.66

    async def test_defaults_to_the_quartet_shape(self):
        result = await run("debate_default_test", subject="Should remote work be the default for software teams?")
        assert len(result.teams.pro) == 2
        assert len(result.teams.con) == 2

    async def test_polishes_common_generated_grammar_glitches(self):
        class BadGrammar(OverridingProvider):
            def rewrite(self, request, data):
                if request.schema_name != "debateTurnOutput":
                    return data
                return {
                    **data,
                    "turns": [
                        {
                            **t,
                            "content": 'You says that "Longer recess helps kids"; however, what about school resources?',
                        }
                        for t in data["turns"]
                    ],
                }

        result = await run(
            "debate_grammar_test",
            BadGrammar(),
            subject="Should schools have longer recess for kids?",
            council_size="duo",
        )
        assert not any("You says" in t.content for t in result.turns)
        assert any("You said" in t.content for t in result.turns)

    async def test_normalizes_generic_side_labels_in_transcript_and_judge_copy(self):
        class SideLabels(OverridingProvider):
            def rewrite(self, request, data):
                if request.schema_name == "debateTurnOutput":
                    return {
                        **data,
                        "turns": [
                            {
                                **t,
                                "content": "The NO side says the plan is risky, but the YES side argues the benefits are substantial."
                                if t["side"] == "pro"
                                else "The YES side says the plan will help, but the NO side points out an implementation risk.",
                            }
                            for t in data["turns"]
                        ],
                    }
                if request.schema_name == "finalSummaryOutput":
                    return {
                        **data,
                        "headline": "The YES side made the stronger case.",
                        "recommendation": "The NO side had concerns, but the pro side answered more clearly.",
                        "strongestPro": ["The YES side gave the clearest benefit."],
                        "strongestCon": ["The con side raised safety worries."],
                        "unresolvedUncertainties": ["The NO side would need stronger evidence."],
                        "whatWouldChangeMind": ["More proof from the con side could change the answer."],
                    }
                return data

        result = await run(
            "debate_side_label_summary_test",
            SideLabels(),
            subject="Should pets be allowed at school?",
            council_size="duo",
        )
        transcript = " ".join(t.content for t in result.turns)
        s = result.summary
        judge_copy = " ".join(
            [
                s.headline,
                s.recommendation,
                *s.strongest_pro,
                *s.strongest_con,
                *s.unresolved_uncertainties,
                *s.what_would_change_mind,
            ]
        )
        assert not re.search(r"\b(?:The\s+)?(?:YES|NO)\s+side\b", transcript)
        assert "my opponent" in transcript
        assert not re.search(r"\b(?:YES|NO)\s+side\b", judge_copy, re.I)
        assert "pro side" in judge_copy
        assert "con side" in judge_copy

    async def test_keeps_narrator_side_labels_out_of_spoken_transcript(self):
        class SideNarration(OverridingProvider):
            def rewrite(self, request, data):
                if request.schema_name != "debateTurnOutput":
                    return data
                return {
                    **data,
                    "turns": [
                        {
                            **t,
                            "content": "The YES side argues that longer recess helps kids focus."
                            if t["side"] == "pro"
                            else "The NO side says longer recess can squeeze out class time.",
                        }
                        for t in data["turns"]
                    ],
                }

        result = await run(
            "debate_side_narration_test",
            SideNarration(),
            subject="Should schools have longer recess for kids?",
            council_size="duo",
        )
        transcript = " ".join(t.content for t in result.turns)
        assert not re.search(r"\b(?:The\s+)?(?:YES|NO)\s+side\b", transcript)
        assert re.search(r"\bmy side\b", transcript)

    async def test_puts_the_opponent_cross_examination_question_into_rebuttal_prompts(self):
        captured = {}

        class Capture(MockLlmProvider):
            async def generate_structured(self, request):
                if request.schema_name == "debateTurnOutput" and "pro advocate rebuttal" in request.role.lower():
                    captured["prompt"] = request.prompt
                return await super().generate_structured(request)

        await run(
            "debate_rebuttal_prompt_test", Capture(), subject="Should kids be allowed to vote?", council_size="duo"
        )
        prompt = json.loads(captured["prompt"])
        assert "answer that exact question first" in " ".join(prompt["rules"])
        assert "?" in json.dumps(prompt["roundGuide"]["questionsToAnswer"][0]["opponentQuestion"])

    async def test_does_not_accept_a_generated_duo_turn_for_the_wrong_side(self):
        class WrongSide(OverridingProvider):
            def rewrite(self, request, data):
                if request.schema_name != "debateTurnOutput" or "con advocate" not in request.role.lower():
                    return data
                return {
                    **data,
                    "turns": [
                        {
                            **t,
                            "agentId": "wrong_yes_agent",
                            "agentName": "Wrong Pro Advocate",
                            "side": "pro",
                            "content": "I support the proposal even though this was the con batch.",
                        }
                        for t in data["turns"]
                    ],
                }

        result = await run(
            "debate_wrong_side_test",
            WrongSide(),
            subject="Should schools have longer recess for kids?",
            council_size="duo",
        )
        opening = [t for t in result.turns if t.round == "opening"]
        assert len([t for t in opening if t.side == "pro"]) == 1
        assert len([t for t in opening if t.side == "con"]) == 1
        assert not any(t.agent_id == "wrong_yes_agent" for t in opening)

    async def test_normalizes_nullable_high_stakes_disclaimers(self):
        class NullableSummary(OverridingProvider):
            def rewrite(self, request, data):
                return {**data, "highStakesDisclaimer": None} if request.schema_name == "finalSummaryOutput" else data

        result = await run(
            "debate_nullable_summary_test",
            NullableSummary(),
            subject="Should schools have longer recess for kids?",
            council_size="duo",
        )
        assert result.status == "complete"
        assert result.summary.high_stakes_disclaimer is None
        assert "highStakesDisclaimer" not in result.summary.dump()

    async def test_normalizes_percentage_confidence_values(self):
        class PercentSummary(OverridingProvider):
            def rewrite(self, request, data):
                return {**data, "confidence": 72} if request.schema_name == "finalSummaryOutput" else data

        result = await run(
            "debate_percent_summary_test",
            PercentSummary(),
            subject="Should schools have longer recess for kids?",
            council_size="duo",
        )
        assert result.status == "complete"
        assert result.summary.confidence == 0.72

    async def test_uses_the_scorecard_confidence_when_summaries_omit_confidence(self):
        class MissingConfidence(OverridingProvider):
            def rewrite(self, request, data):
                if request.schema_name != "finalSummaryOutput":
                    return data
                return {k: v for k, v in data.items() if k != "confidence"}

        result = await run(
            "debate_missing_summary_confidence_test",
            MissingConfidence(),
            subject="Should schools have longer recess for kids?",
            council_size="duo",
        )
        assert result.status == "complete"
        assert result.summary.confidence == result.scorecard.confidence


# ----------------------------------------------- fallback reporting on a run


class SelectivelyFailing(MockLlmProvider):
    def __init__(self, failing_roles: list[str]):
        self.failing_roles = failing_roles

    async def generate_structured(self, request):
        if any(role in request.role for role in self.failing_roles):
            raise LlmProviderFailure(
                f"no usable response for {request.role}",
                ModelSnapshot(
                    id=f"failed-{request.role}",
                    provider="openrouter",
                    model="openai/gpt-4o-mini",
                    role=request.role,
                    configured=True,
                    failure=f"no usable response for {request.role}",
                ),
            )
        return await super().generate_structured(request)


class PlainError(MockLlmProvider):
    def __init__(self, failing_roles: list[str]):
        self.failing_roles = failing_roles

    async def generate_structured(self, request):
        if any(role in request.role for role in self.failing_roles):
            raise RuntimeError(f"no usable response for {request.role}")
        return await super().generate_structured(request)


class TestFallbackReporting:
    async def test_records_nothing_when_every_step_got_a_real_answer(self):
        result = await run("debate_no_placeholders", subject="Should schools have longer recess for kids?")
        assert result.placeholders.dump() == {}

    async def test_names_the_steps_that_fell_back_keyed_by_round(self):
        result = await run(
            "debate_placeholders_recorded",
            SelectivelyFailing(["rebuttal round", "final summary"]),
            subject="Should schools have longer recess for kids?",
        )
        assert result.status == "complete"
        assert "no usable response" in result.placeholders.turns.rebuttal.reason
        assert "no usable response" in result.placeholders.summary.reason
        assert result.placeholders.turns.opening is None
        assert result.placeholders.scouts is None
        assert result.placeholders.scorecard is None

    async def test_keeps_one_fallback_snapshot_per_failed_step(self):
        result = await run(
            "debate_distinct_fallback_snapshots",
            PlainError(["rebuttal round", "cross-examination round"]),
            subject="Should schools have longer recess for kids?",
        )
        failed = [s for s in result.model_snapshots if s.failure]
        roles = [s.role for s in failed]
        assert "rebuttal round" in roles
        assert "cross-examination round" in roles
        assert len({s.id for s in failed}) == len(failed)

    async def test_reports_both_rounds_as_fallbacks_without_a_snapshot(self):
        result = await run(
            "debate_plain_error_placeholders",
            PlainError(["rebuttal round", "cross-examination round"]),
            subject="Should schools have longer recess for kids?",
        )
        assert result.placeholders.turns.rebuttal is not None
        assert result.placeholders.turns.cross_examination is not None

    async def test_names_the_model_on_real_turns_and_leaves_it_off_fallback_turns(self):
        result = await run(
            "debate_turn_model_attribution",
            SelectivelyFailing(["rebuttal round"]),
            subject="Should schools have longer recess for kids?",
        )
        opening = [t for t in result.turns if t.round == "opening"]
        rebuttal = [t for t in result.turns if t.round == "rebuttal"]
        assert opening and all(t.model == "deterministic-template" for t in opening)
        assert rebuttal and all(t.model is None for t in rebuttal)

    async def test_records_the_council_shape_it_actually_ran(self):
        quartet = await run("debate_shape_quartet", subject="Should schools have longer recess for kids?")
        duo = await run("debate_shape_duo", subject="Should schools have longer recess for kids?", council_size="duo")
        assert quartet.council_size == "quartet"
        assert duo.council_size == "duo"


# --------------------------------------------------------- per-call override


class TestPerCallModelOverride:
    async def test_calls_the_requested_model_instead_of_the_routed_one(self):
        fake = FakeHttp(lambda _r: reply('{"ok":true}'))
        config = load_debate_runtime_config(
            {"POLYVISE_ENABLE_MOCK_LLM": "false", "POLYVISE_QUICK_MODEL": "google/gemini-2.5-flash"}
        )
        provider = OpenRouterLlmProvider(config, "test-openrouter-key", transport=fake.transport)
        assert provider.model_for_role("model lab") == "google/gemini-2.5-flash"
        result = await provider.generate_structured(
            LlmRequest(role="model lab", schema_name="labAnswerOutput", prompt="{}", model="anthropic/claude-opus-4.8")
        )
        assert '"model":"anthropic/claude-opus-4.8"' in fake.requests[0].content.decode()
        assert result.snapshot.model == "anthropic/claude-opus-4.8"

    async def test_keeps_snapshot_ids_distinct_when_one_role_asks_several_models(self):
        provider = MockLlmProvider()
        first = await provider.generate_structured(
            LlmRequest(
                role="model lab", schema_name="labAnswerOutput", prompt="{}", fallback={}, model="openai/gpt-5.5"
            )
        )
        second = await provider.generate_structured(
            LlmRequest(
                role="model lab",
                schema_name="labAnswerOutput",
                prompt="{}",
                fallback={},
                model="google/gemini-2.5-flash",
            )
        )
        assert first.snapshot.id != second.snapshot.id

    async def test_leaves_role_routed_snapshot_ids_unchanged(self):
        result = await MockLlmProvider().generate_structured(
            LlmRequest(role="claim builder", schema_name="claimOutput", prompt="{}", fallback={})
        )
        assert result.snapshot.id == "mock-claim-builder"
