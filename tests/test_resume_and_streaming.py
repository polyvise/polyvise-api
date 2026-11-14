"""Ports of polyvise-core `debate-resume.test.ts`, `debate-streaming.test.ts` and `mode-resume.test.ts`."""

from __future__ import annotations

import asyncio
import json

import pytest

from helpers import RECESS_SOURCE, FakeEvidence
from polyvise_api.core.checkpoint import CheckpointMismatchError, RunCheckpoint
from polyvise_api.core.config import load_debate_runtime_config
from polyvise_api.core.consensus_engine import ConsensusExecutionOptions, run_consensus
from polyvise_api.core.debate_engine import DebateExecutionOptions, run_hybrid_council_debate
from polyvise_api.core.llm import LlmRequest, LlmResult, MockLlmProvider
from polyvise_api.core.panel_engine import AdvisoryPanelExecutionOptions, run_advisory_panel
from polyvise_api.core.types import DebateRequest, TurnsEvent

pytestmark = pytest.mark.anyio

DUO = DebateRequest(subject="Should schools have longer recess?", council_size="duo")


def turns_of(events) -> list[dict]:
    return [turn.dump() for event in events if isinstance(event, TurnsEvent) for turn in event.turns]


# ------------------------------------------------------- debate-resume.test.ts

RESUME_CONFIG = load_debate_runtime_config({}).with_(max_rounds=4, allow_deterministic_fallbacks=False)


@pytest.mark.parametrize(
    "failed_role",
    [
        "pro advocate claim builder",
        "con advocate claim builder",
        "pro advocate opening round",
        "con advocate opening round",
        "con advocate closing round",
        "scorecard judge",
        "final summary",
    ],
)
async def test_retries_only_unfinished_operations(failed_role: str):
    evidence = FakeEvidence([RECESS_SOURCE])
    state = {"fail": True, "checkpoint": None}
    calls: list[str] = []
    delivered: list = []

    class Provider(MockLlmProvider):
        async def generate_structured(self, request: LlmRequest) -> LlmResult:
            calls.append(request.role)
            if state["fail"] and request.role == failed_role:
                raise RuntimeError("Model timed out")
            return await super().generate_structured(request)

    def save(value: RunCheckpoint) -> None:
        state["checkpoint"] = RunCheckpoint.model_validate(json.loads(value.model_dump_json(by_alias=True)))

    def options(**extra) -> DebateExecutionOptions:
        return DebateExecutionOptions(
            provider=Provider(),
            config=RESUME_CONFIG,
            stream_turns=True,
            on_checkpoint=save,
            emit=delivered.append,
            evidence=evidence,
            **extra,
        )

    with pytest.raises(RuntimeError, match="timed out"):
        await run_hybrid_council_debate("resume", DUO, None, options())
    completed_calls = calls[:-1]
    old_turns = turns_of(delivered)
    original = state["checkpoint"]
    assert original.failed_step

    state["fail"] = False
    calls.clear()
    delivered.clear()
    run = await run_hybrid_council_debate("resume", DUO, None, options(checkpoint=original))

    assert calls[0] == failed_role
    for role in completed_calls:
        assert role not in calls
    assert evidence.calls == 1
    assert run.id == original.run_id
    assert run.started_at == original.started_at
    assert [t.dump() for t in run.turns[: len(old_turns)]] == old_turns
    assert turns_of(delivered) == [t.dump() for t in run.turns]
    assert run.status == "complete"


async def test_retries_evidence_gathering_without_regenerating_teams():
    evidence = FakeEvidence([RECESS_SOURCE])
    evidence.fail_next.append(RuntimeError("Search timed out"))
    saved = {}
    options = DebateExecutionOptions(
        config=RESUME_CONFIG, provider=MockLlmProvider(), evidence=evidence, on_checkpoint=lambda c: saved.update(c=c)
    )
    with pytest.raises(RuntimeError, match="Search timed out"):
        await run_hybrid_council_debate("search", DUO, None, options)
    teams = saved["c"].completed["teams"].value
    options.checkpoint = saved["c"]
    run = await run_hybrid_council_debate("search", DUO, None, options)
    assert evidence.calls == 2
    assert run.teams.dump() == teams


async def test_rejects_checkpoints_for_another_question_or_debate_before_making_calls():
    evidence = FakeEvidence([RECESS_SOURCE])
    saved = {}
    await run_hybrid_council_debate(
        "original",
        DUO,
        None,
        DebateExecutionOptions(
            config=RESUME_CONFIG,
            provider=MockLlmProvider(),
            evidence=evidence,
            on_checkpoint=lambda c: saved.update(c=c),
        ),
    )
    evidence.calls = 0
    with pytest.raises(CheckpointMismatchError, match="different debate"):
        await run_hybrid_council_debate(
            "other", DUO, None, DebateExecutionOptions(config=RESUME_CONFIG, checkpoint=saved["c"], evidence=evidence)
        )
    other = DUO.model_copy(update={"subject": "Another question?"})
    with pytest.raises(CheckpointMismatchError, match="different debate"):
        await run_hybrid_council_debate(
            "original",
            other,
            None,
            DebateExecutionOptions(config=RESUME_CONFIG, checkpoint=saved["c"], evidence=evidence),
        )
    assert evidence.calls == 0


# ---------------------------------------------------- debate-streaming.test.ts

STREAM_CONFIG = load_debate_runtime_config({}).with_(max_rounds=4)
STREAM_SOURCE = {
    "id": "recess-study",
    "title": "Recess and classroom attention",
    "url": "https://example.edu/recess",
    "publisher": "School research team",
    "snippet": "A planned break can help students return to lessons.",
    "quality": "expert",
    "retrievedVia": "tavily",
    "status": "accepted",
}


async def test_requests_brief_turns_without_cutting_a_longer_response():
    prompts: list[dict] = []
    long_answer = (
        "I support more recess because students need time to move, rest, and talk with friends. " * 8
    ).strip()

    class Capture(MockLlmProvider):
        async def generate_structured(self, request: LlmRequest) -> LlmResult:
            if request.schema_name == "debateTurnOutput":
                prompts.append(json.loads(request.prompt))
                if request.role == "pro advocate opening round":
                    fallback = json.loads(json.dumps(request.fallback))
                    fallback["turns"][0]["content"] = long_answer
                    return await super().generate_structured(request.model_copy(update={"fallback": fallback}))
            return await super().generate_structured(request)

    run = await run_hybrid_council_debate(
        "brief-turns",
        DUO,
        None,
        DebateExecutionOptions(
            provider=Capture(), config=STREAM_CONFIG, stream_turns=True, evidence=FakeEvidence([STREAM_SOURCE])
        ),
    )
    assert len(prompts) == 9
    for prompt in prompts:
        rules = " ".join(prompt["rules"])
        assert "30-60 words" in rules
        assert "never truncate" in rules
        assert "35 to 100 words" not in rules
        if prompt["round"] == "cross_examination":
            assert "15-35 words" in rules
            assert "exactly one" in rules
    assert next(t for t in run.turns if t.round == "opening" and t.side == "pro").content == long_answer


@pytest.mark.parametrize("stream_turns", [True, False])
async def test_streams_only_when_opted_in(stream_turns: bool):
    con_started = asyncio.Event()
    release_con = asyncio.Event()
    events: list[TurnsEvent] = []

    class DelayedCon(MockLlmProvider):
        async def generate_structured(self, request: LlmRequest) -> LlmResult:
            if request.role == "con advocate opening round":
                con_started.set()
                await release_con.wait()
            return await super().generate_structured(request)

    task = asyncio.create_task(
        run_hybrid_council_debate(
            "streamed-debate",
            DUO,
            None,
            DebateExecutionOptions(
                provider=DelayedCon(),
                config=STREAM_CONFIG,
                stream_turns=stream_turns,
                evidence=FakeEvidence([STREAM_SOURCE]),
                emit=lambda event: events.append(event) if isinstance(event, TurnsEvent) else None,
            ),
        )
    )
    await con_started.wait()
    try:
        assert len(events) == (1 if stream_turns else 0)
        if stream_turns:
            assert events[0].round == "opening"
            assert [t.side for t in events[0].turns] == ["pro"]
    finally:
        release_con.set()
    run = await task
    streamed = [t for e in events for t in e.turns]
    assert [t.dump() for t in streamed] == [t.dump() for t in run.turns]
    assert len({t.id for t in streamed}) == len(run.turns)
    assert len([e for e in events if e.round == "opening"]) == (2 if stream_turns else 1)


class FailedCon(MockLlmProvider):
    async def generate_structured(self, request: LlmRequest) -> LlmResult:
        if request.role == "con advocate opening round":
            raise RuntimeError("Con model unavailable")
        return await super().generate_structured(request)


async def test_marks_only_the_failed_speakers_event_as_a_placeholder():
    events: list[TurnsEvent] = []
    run = await run_hybrid_council_debate(
        "partial-batch",
        DUO,
        None,
        DebateExecutionOptions(
            provider=FailedCon(),
            config=STREAM_CONFIG,
            stream_turns=True,
            evidence=FakeEvidence([STREAM_SOURCE]),
            emit=lambda e: events.append(e) if isinstance(e, TurnsEvent) else None,
        ),
    )
    opening = [e for e in events if e.round == "opening"]
    assert opening[0].placeholder is None
    assert "Con model unavailable" in opening[1].placeholder.reason
    assert run.placeholders.turns.opening == opening[1].placeholder
    assert [t.dump() for e in events for t in e.turns] == [t.dump() for t in run.turns]


async def test_keeps_a_delivered_yes_statement_if_no_fails_without_fallback():
    events: list[TurnsEvent] = []
    with pytest.raises(RuntimeError, match="Con model unavailable"):
        await run_hybrid_council_debate(
            "failed-batch",
            DUO,
            None,
            DebateExecutionOptions(
                provider=FailedCon(),
                config=STREAM_CONFIG.with_(allow_deterministic_fallbacks=False),
                stream_turns=True,
                evidence=FakeEvidence([STREAM_SOURCE]),
                emit=lambda e: events.append(e) if isinstance(e, TurnsEvent) else None,
            ),
        )
    assert len(events) == 1
    assert events[0].turns[0].side == "pro"


# ----------------------------------------------------------- mode-resume.test.ts

MODE_CONFIG = load_debate_runtime_config({}).with_(allow_deterministic_fallbacks=False)


@pytest.mark.parametrize(
    "mode,fail_at",
    [
        ("consensus", 1),
        ("consensus", 3),
        ("consensus", 6),
        ("consensus", 8),
        ("advisory_panel", 1),
        ("advisory_panel", 3),
        ("advisory_panel", 5),
    ],
)
async def test_resumes_mode_at_operation_preserving_completed_contributions(mode: str, fail_at: int):
    evidence = FakeEvidence([])
    request = DebateRequest(
        subject="Should we use a four-day work week?", mode=mode, consensus={"agentCount": 3, "rounds": 2}
    )
    state = {"calls": 0, "checkpoint": None}

    class Provider(MockLlmProvider):
        async def generate_structured(self, request_: LlmRequest) -> LlmResult:
            state["calls"] += 1
            if state["calls"] == fail_at:
                raise RuntimeError("Provider timed out")
            return await super().generate_structured(request_)

    def save(value: RunCheckpoint) -> None:
        state["checkpoint"] = RunCheckpoint.model_validate(json.loads(value.model_dump_json(by_alias=True)))

    def options(**extra):
        cls = ConsensusExecutionOptions if mode == "consensus" else AdvisoryPanelExecutionOptions
        return cls(config=MODE_CONFIG, provider=Provider(), on_checkpoint=save, evidence=evidence, **extra)

    runner = run_consensus if mode == "consensus" else run_advisory_panel
    with pytest.raises(RuntimeError, match="timed out"):
        await runner("resume", request, None, options())
    before = state["checkpoint"]
    result = await runner("resume", request, None, options(checkpoint=before))

    assert state["calls"] == (8 if mode == "consensus" else 5) + 1
    assert result.id == before.run_id
    assert result.started_at == before.started_at
    assert evidence.calls == 1
    contributions = (
        [p.dump() for r in result.result.rounds for p in r.positions]
        if result.result.mode == "consensus"
        else [a.dump() for a in result.result.advice]
    )
    for key, cached in before.completed.items():
        if key.startswith("position:"):
            assert cached.value["position"] in contributions
        if key.startswith("advice:"):
            assert cached.value["entry"] in contributions
    assert len({c["id"] for c in contributions}) == len(contributions)
    assert result.status == "complete"
    with pytest.raises(CheckpointMismatchError, match="different debate"):
        await runner("different", request, None, options(checkpoint=before))


async def test_stops_before_more_model_calls_if_checkpoint_persistence_fails():
    calls = {"n": 0}

    class Spy(MockLlmProvider):
        async def generate_structured(self, request):
            calls["n"] += 1
            return await super().generate_structured(request)

    def broken(_checkpoint):
        raise RuntimeError("Storage unavailable")

    with pytest.raises(RuntimeError, match="Storage unavailable"):
        await run_advisory_panel(
            "save",
            DebateRequest(subject="Should we expand?"),
            None,
            AdvisoryPanelExecutionOptions(
                config=MODE_CONFIG, provider=Spy(), on_checkpoint=broken, evidence=FakeEvidence([])
            ),
        )
    assert calls["n"] == 0
