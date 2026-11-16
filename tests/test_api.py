"""HTTP API tests: every capability polyvise-ai and debatefrog take from core, over the wire."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from helpers import FakeHttp, fallback_reply, reply, role_of
from polyvise_api.api import create_app
from polyvise_api.api.models import PromptPolicy
from polyvise_api.api.providers import apply_prompt_policy
from polyvise_api.api.runs import config_for_run
from polyvise_api.api.settings import ApiSettings
from polyvise_api.core.types import DebateRequest

LIVE = {
    "enableMockLlm": False,
    "evidenceProvider": "mock",
    "llmMaxAttempts": 1,
    "apiRetryBaseDelayMs": 1,
    "allowDeterministicFallbacks": False,
}
RECESS = {"subject": "Should schools have longer recess?", "councilSize": "duo"}


def client(fake: FakeHttp | None = None, **settings: Any) -> TestClient:
    return TestClient(create_app(ApiSettings(**settings), http_transport=fake.transport if fake else None))


def events(text: str) -> list[tuple[str, Any]]:
    parsed = []
    for block in text.split("\n\n"):
        lines = [line for line in block.splitlines() if not line.startswith(":")]
        if not lines:
            continue
        name = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
        parsed.append((name, data))
    return parsed


class FailOnce:
    """OpenRouter stand-in that fails the first call for one role, then echoes drafts."""

    def __init__(self, role: str):
        self.role = role
        self.failed = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if not self.failed and role_of(request) == self.role:
            self.failed = True
            return httpx.Response(503, json={"error": {"message": "Model timed out"}})
        return fallback_reply(request)


@pytest.fixture
def openrouter_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


# ------------------------------------------------------------------ access


def test_health_is_open_and_v1_requires_a_key_when_configured():
    with client(api_keys=frozenset({"secret"})) as api:
        assert api.get("/health").json()["status"] == "ok"
        assert api.get("/v1/config").status_code == 401
        assert api.get("/v1/config", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert api.get("/v1/config", headers={"Authorization": "Bearer secret"}).status_code == 200
        assert api.get("/v1/config", headers={"X-API-Key": "secret"}).status_code == 200


def test_production_refuses_to_start_without_strong_api_keys():
    with pytest.raises(RuntimeError, match="POLYVISE_API_KEY_<CLIENT>"):
        ApiSettings.from_env({"POLYVISE_ENV": "production"})
    with pytest.raises(RuntimeError, match="at least 32 characters"):
        ApiSettings.from_env({"POLYVISE_ENV": "production", "POLYVISE_API_KEY_DEBATEFROG": "changeme"})
    ai, frog, legacy = "a" * 64, "f" * 64, "l" * 64
    settings = ApiSettings.from_env(
        {
            "POLYVISE_ENV": "production",
            "POLYVISE_API_KEY_POLYVISE_AI": ai,
            "POLYVISE_API_KEY_DEBATEFROG": f" {frog}\n",
            "POLYVISE_API_KEYS": legacy,
        }
    )
    assert settings.api_keys == {ai, frog, legacy}
    assert ApiSettings.from_env({"POLYVISE_API_KEY_LOCAL": "short"}).api_keys == {"short"}


# -------------------------------------------------------------- sync runs


def test_hybrid_council_run_returns_the_flat_run_framing_and_checkpoint():
    with client() as api:
        body = api.post("/v1/runs", json={"request": RECESS, "debateId": "debate_flat"}).json()
    assert body["debateId"] == "debate_flat"
    assert body["framed"]["resolution"] == "Should schools have longer recess?"
    assert body["run"]["status"] == "complete"
    assert body["run"]["councilSize"] == "duo"
    assert "result" not in body["run"]
    assert body["checkpoint"]["runId"] == body["run"]["id"]
    assert "summary" in body["checkpoint"]["completed"]


def test_hybrid_council_run_can_return_the_shared_envelope():
    with client() as api:
        body = api.post("/v1/runs", json={"request": RECESS, "options": {"envelope": True}}).json()
    assert body["run"]["result"]["mode"] == "hybrid_council"


@pytest.mark.parametrize("mode,key", [("consensus", "rounds"), ("advisory_panel", "advice")])
def test_consensus_and_panel_runs_return_envelopes(mode: str, key: str):
    with client() as api:
        body = api.post(
            "/v1/runs",
            json={
                "request": {
                    "subject": "Should we ship on Friday?",
                    "mode": mode,
                    "consensus": {"agentCount": 3, "rounds": 2},
                }
            },
        ).json()
    assert body["run"]["result"]["mode"] == mode
    assert body["run"]["result"][key]


@pytest.mark.parametrize(
    "request_body,message",
    [
        ({"subject": "AI"}, "Enter at least a short subject."),
        ({"subject": "x" * 601}, "Keep the subject under 600 characters."),
        ({"subject": "Should we ship?", "context": "c" * 1601}, "Keep context under 1600 characters."),
        ({"subject": "Should we ship?", "models": {"yes": "  "}}, "Model id cannot be empty."),
        ({"subject": "Should we ship?", "mode": "consensus", "consensus": {"agentCount": 99}}, None),
        ({"subject": "Should we ship?", "mode": "advisory_panel", "panel": {"lenses": ["economist"]}}, None),
    ],
)
def test_invalid_requests_report_each_issue(request_body: dict, message: str | None):
    with client() as api:
        response = api.post("/v1/runs", json={"request": request_body})
    assert response.status_code == 422
    issues = response.json()["issues"]
    assert issues
    if message:
        assert issues[0]["message"] == message


def test_failed_run_reports_a_resumable_failure_and_resumes_only_unfinished_work(openrouter_key):
    fake = FakeHttp(FailOnce("final summary"))
    options = {"config": LIVE}
    with client(fake) as api:
        failed = api.post("/v1/runs", json={"request": RECESS, "debateId": "debate_resume", "options": options})
        assert failed.status_code == 502
        failure = failed.json()["failure"]
        assert failure["failedStep"] == "summary"
        assert failure["step"] == "final summary"
        assert failure["snapshot"]["role"] == "final summary"
        assert (
            failed.json()["error"]
            == "openai/gpt-4.1 timed out during final summary. Try a faster model or try again later."
        )
        assert failure["message"] == "Model timed out"
        calls_before = fake.calls

        resumed = api.post(
            "/v1/runs",
            json={
                "request": RECESS,
                "debateId": "debate_resume",
                "options": {**options, "checkpoint": failure["checkpoint"]},
            },
        )
    assert resumed.status_code == 200
    assert resumed.json()["run"]["id"] == failure["checkpoint"]["runId"]
    assert [role_of(r) for r in fake.requests[calls_before:]] == ["final summary"]


def test_a_checkpoint_for_another_question_is_rejected():
    with client() as api:
        checkpoint = api.post("/v1/runs", json={"request": RECESS, "debateId": "debate_a"}).json()["checkpoint"]
        response = api.post(
            "/v1/runs",
            json={
                "request": {**RECESS, "subject": "Another question?"},
                "debateId": "debate_a",
                "options": {"checkpoint": checkpoint},
            },
        )
    assert response.status_code == 409
    assert "different debate" in response.json()["failure"]["message"]


# ---------------------------------------------------------------- streaming


def test_stream_delivers_live_events_speaker_batches_then_result_and_complete():
    with client() as api:
        response = api.post("/v1/runs/stream", json={"request": RECESS, "options": {"streamTurns": True}})
    assert response.headers["content-type"].startswith("text/event-stream")
    stream = events(response.text)
    names = [name for name, _ in stream]
    assert names[0] == "debate"
    assert names[-2:] == ["result", "complete"]
    for kind in ("stage", "framed", "scouts", "teams", "sources", "claims", "argument_map", "scorecard", "summary"):
        assert kind in names
    opening = [data for name, data in stream if name == "turns" and data["round"] == "opening"]
    assert [[t["side"] for t in batch["turns"]] for batch in opening] == [["pro"], ["con"]]
    result = dict(stream)["result"]["run"]
    streamed = [t for name, data in stream if name == "turns" for t in data["turns"]]
    assert streamed == result["turns"]


def test_stream_failure_ends_with_failure_then_error(openrouter_key):
    fake = FakeHttp(FailOnce("scorecard judge"))
    with client(fake) as api:
        stream = events(
            api.post(
                "/v1/runs/stream", json={"request": RECESS, "options": {"config": LIVE, "includeCheckpoints": True}}
            ).text
        )
    names = [name for name, _ in stream]
    assert names[-2:] == ["failure", "error"]
    assert "checkpoint" in names
    failure = dict(stream)["failure"]
    assert failure["failedStep"] == "scorecard"
    assert "scorecard judge" in dict(stream)["error"]["message"]


# --------------------------------------------------------- background jobs


def test_jobs_replay_events_to_late_subscribers_and_report_status():
    with client() as api:
        started = api.post("/v1/jobs", json={"request": RECESS, "debateId": "debate_job"})
        assert started.status_code == 202
        assert started.json()["framed"]["topicKind"]
        stream = events(api.get("/v1/jobs/debate_job/events").text)
        assert [name for name, _ in stream][-2:] == ["complete", "closed"]
        status = api.get("/v1/jobs/debate_job").json()
        late = events(api.get("/v1/jobs/debate_job/events").text)
        assert api.get("/v1/jobs/missing").status_code == 404
    assert status["status"] == "complete"
    assert status["run"]["status"] == "complete"
    assert status["resumable"] is False
    assert [name for name, _ in late] == [name for name, _ in stream]


def test_job_events_resume_after_the_last_event_a_client_saw():
    with client() as api:
        api.post("/v1/jobs", json={"request": RECESS, "debateId": "debate_ids"})
        full = api.get("/v1/jobs/debate_ids/events").text
        ids = [line[4:] for line in full.splitlines() if line.startswith("id: ")]
        names = [name for name, _ in events(full)]
        assert ids == [f"0:{n}" for n in range(1, len(names))]  # every event but `closed`
        by_query = events(api.get("/v1/jobs/debate_ids/events", params={"after": ids[2]}).text)
        by_header = events(api.get("/v1/jobs/debate_ids/events", headers={"Last-Event-ID": ids[-1]}).text)
        other_attempt = events(api.get("/v1/jobs/debate_ids/events", params={"after": "7:3"}).text)
        malformed = events(api.get("/v1/jobs/debate_ids/events", params={"after": "nonsense"}).text)
    assert [name for name, _ in by_query] == names[3:]
    assert [name for name, _ in by_header] == ["closed"]
    assert [name for name, _ in other_attempt] == names
    assert [name for name, _ in malformed] == names


def test_routing_reports_the_slot_and_model_for_each_role():
    with client() as api:
        routes = api.post(
            "/v1/routing",
            json={
                "roles": [
                    "pro advocate opening round",
                    "con advocate closing round",
                    "scorecard judge",
                    "claim builder",
                    "panel economist",
                    "stance scout",
                ],
                "config": {"deepModel": "openai/gpt-4.1"},
            },
        ).json()["routes"]
        assert api.post("/v1/routing", json={"roles": []}).status_code == 422
    assert [route["slot"] for route in routes] == ["yes", "no", "judge", "deep", "deep", "quick"]
    assert routes[3] == {"role": "claim builder", "slot": "deep", "model": "openai/gpt-4.1"}


def test_jobs_resume_once_from_the_checkpoint(openrouter_key):
    fake = FakeHttp(FailOnce("con advocate closing round"))
    with client(fake) as api:
        api.post(
            "/v1/jobs",
            json={"request": RECESS, "debateId": "debate_retry", "options": {"config": LIVE, "streamTurns": True}},
        )
        first = events(api.get("/v1/jobs/debate_retry/events").text)
        assert [name for name, _ in first][-2:] == ["error", "closed"]
        failed = api.get("/v1/jobs/debate_retry").json()
        assert failed["status"] == "failed"
        assert failed["resumable"] is True
        assert failed["failure"]["failedStep"].startswith("turn:closing")
        assert "checkpoint" not in failed["failure"]
        saved = api.get("/v1/jobs/debate_retry/checkpoint").json()["checkpoint"]
        assert saved["failedStep"] == failed["failure"]["failedStep"]

        assert api.post("/v1/jobs/debate_retry/resume", json={"attempt": 5}).status_code == 409
        calls_before = fake.calls
        resumed = api.post("/v1/jobs/debate_retry/resume", json={"attempt": 0})
        assert resumed.status_code == 202
        assert resumed.json()["attempt"] == 1
        second = events(api.get("/v1/jobs/debate_retry/events").text)
        done = api.get("/v1/jobs/debate_retry").json()
        again = api.post("/v1/jobs/debate_retry/resume", json={"attempt": 1})
    assert "error" not in [name for name, _ in second]
    assert [name for name, _ in second][-2:] == ["complete", "closed"]
    assert done["status"] == "complete"
    assert done["run"]["id"] == saved["runId"]
    assert role_of(fake.requests[calls_before]) == "con advocate closing round"
    first_turns = [t["id"] for name, data in first if name == "turns" for t in data["turns"]]
    assert [t["id"] for t in done["run"]["turns"]][: len(first_turns)] == first_turns
    assert again.status_code == 409


# ------------------------------------------------- provider composition


def test_routing_sends_each_debatefrog_round_to_its_own_model(openrouter_key):
    fake = FakeHttp(fallback_reply)
    routing = {
        "rules": [
            {"contains": ["judge", "summary", "scorecard"], "model": "openai/gpt-4.1"},
            {"contains": ["cross-examination"], "model": "openai/cross"},
            {"contains": ["rebuttal"], "model": "openai/rebuttal"},
            {"contains": ["closing"], "model": "openai/closing"},
        ],
        "defaultModel": "openai/opening",
    }
    with client(fake) as api:
        body = api.post(
            "/v1/runs",
            json={"request": RECESS, "options": {"config": {**LIVE, "maxRounds": 4}, "provider": {"routing": routing}}},
        ).json()
    sent = {role_of(r): json.loads(r.content)["model"] for r in fake.requests}
    assert sent["pro advocate claim builder"] == "openai/opening"
    assert sent["pro advocate opening round"] == "openai/opening"
    assert sent["con advocate cross-examination round"] == "openai/cross"
    assert sent["pro advocate rebuttal round"] == "openai/rebuttal"
    assert sent["con advocate closing round"] == "openai/closing"
    assert sent["judge review round"] == "openai/gpt-4.1"
    assert sent["scorecard judge"] == "openai/gpt-4.1"
    assert sent["final summary"] == "openai/gpt-4.1"
    closing = [t for t in body["run"]["turns"] if t["round"] == "closing"]
    assert {t["model"] for t in closing} == {"openai/closing"}


TERMINOLOGY = "This is Polyvise. Refer to debate participants using their supplied names."
LENGTH = "Response word limits: use at most 1,200 words."


def test_prompt_policy_reproduces_polyvise_ais_terminology_wrapper():
    policy = PromptPolicy(fields={"polyviseParticipantNaming": TERMINOLOGY, "responseLengthGuidance": LENGTH})
    merged = json.loads(apply_prompt_policy('{"task":"x","rules":["a"]}', "claimOutput", policy))
    assert merged == {
        "task": "x",
        "rules": ["a"],
        "polyviseParticipantNaming": TERMINOLOGY,
        "responseLengthGuidance": LENGTH,
    }
    assert (
        apply_prompt_policy("TASK: advise", "panelAdviceOutput", policy) == f"TASK: advise\n\n{TERMINOLOGY}\n\n{LENGTH}"
    )
    assert apply_prompt_policy("[1,2]", "x", policy) == f"[1,2]\n\n{TERMINOLOGY}\n\n{LENGTH}"


def test_prompt_policy_replaces_core_length_rules_like_debatefrog():
    policy = PromptPolicy(
        remove_rules_starting_with=["Aim for about 30-60 words", "Cross-examination round job:"],
        append_rules=["Write for a 10-year-old."],
        rules_by_schema={"finalSummaryOutput": ["Keep the headline short."]},
        rules_by_round={"cross_examination": ["Tough Questions: ask exactly one clear question."]},
    )
    prompt = json.dumps(
        {
            "round": "cross_examination",
            "rules": ["Aim for about 30-60 words in each turn.", "Keep ids.", "Cross-examination round job: ask."],
        }
    )
    assert json.loads(apply_prompt_policy(prompt, "debateTurnOutput", policy))["rules"] == [
        "Keep ids.",
        "Write for a 10-year-old.",
        "Tough Questions: ask exactly one clear question.",
    ]
    summary = json.loads(apply_prompt_policy('{"rules":[]}', "finalSummaryOutput", policy))
    assert summary["rules"] == ["Write for a 10-year-old.", "Keep the headline short."]
    assert apply_prompt_policy("not json", "debateTurnOutput", policy) == "not json"


def test_callback_provider_carries_policy_prompts_and_reports_failures():
    prompts: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "app.internal"
        assert request.headers["x-internal"] == "1"
        payload = json.loads(request.content)
        prompts.append(payload)
        snapshot = {
            "id": f"cb-{payload['role']}",
            "provider": "openrouter",
            "model": payload.get("model") or "app/model",
            "role": payload["role"],
            "configured": True,
        }
        if payload["role"] == "final summary":
            return httpx.Response(
                500,
                json={
                    "error": "Semantic validation failed",
                    "snapshot": {**snapshot, "failure": "Semantic validation failed"},
                },
            )
        return httpx.Response(200, json={"data": payload["fallback"], "snapshot": snapshot})

    fake = FakeHttp(handler)
    provider = {
        "callback": {"url": "https://app.internal/llm", "headers": {"x-internal": "1"}},
        "routing": {
            "rules": [{"contains": ["judge", "summary", "scorecard"], "model": "app/judge"}],
            "defaultModel": "app/debater",
        },
        "promptPolicy": {"fields": {"polyviseParticipantNaming": TERMINOLOGY}},
    }
    with client(fake, callback_hosts=frozenset({"app.internal"})) as api:
        response = api.post(
            "/v1/runs",
            json={
                "request": RECESS,
                "options": {
                    "config": {"allowDeterministicFallbacks": False, "evidenceProvider": "mock"},
                    "provider": provider,
                },
            },
        )
        rejected = api.post(
            "/v1/runs",
            json={"request": RECESS, "options": {"provider": {"callback": {"url": "https://evil.example/llm"}}}},
        )
    assert response.status_code == 502
    failure = response.json()["failure"]
    assert failure["model"] == "app/judge"
    assert failure["snapshot"]["failure"] == "Semantic validation failed"
    assert all(json.loads(p["prompt"])["polyviseParticipantNaming"] == TERMINOLOGY for p in prompts)
    assert {p["model"] for p in prompts if "advocate" in p["role"]} == {"app/debater"}
    assert rejected.status_code == 400
    assert "not allowed" in rejected.json()["error"]


# ------------------------------------------------------------- generation


def test_generate_calls_one_model_directly_or_validates_and_repairs(openrouter_key):
    fake = FakeHttp(
        [
            reply('{"answer":"direct"}'),
            reply('{"headline":"","recommendation":"r"}'),
            reply('{"headline":"Fixed","recommendation":"Clear."}'),
            lambda _r: httpx.Response(401, json={"error": {"message": "No credit"}}),
        ]
    )
    config = {"enableMockLlm": False, "apiRetryBaseDelayMs": 1}
    with client(fake) as api:
        direct = api.post(
            "/v1/generate",
            json={
                "role": "model lab",
                "schemaName": "lab",
                "prompt": "Hi?",
                "model": "x-ai/grok-4.5",
                "config": config,
            },
        ).json()
        repaired = api.post(
            "/v1/generate",
            json={
                "role": "final summary",
                "schemaName": "finalSummaryOutput",
                "prompt": "{}",
                "validateWith": "finalSummaryOutput",
                "fallback": {"headline": "H", "recommendation": "R"},
                "model": "openai/gpt-4.1",
                "config": config,
            },
        ).json()
        failed = api.post(
            "/v1/generate", json={"role": "model lab", "schemaName": "lab", "prompt": "Hi?", "config": config}
        )
        unknown = api.post(
            "/v1/generate", json={"role": "r", "schemaName": "s", "prompt": "p", "validateWith": "nope", "fallback": {}}
        )
    assert direct["data"] == {"answer": "direct"}
    assert direct["snapshot"]["model"] == "x-ai/grok-4.5"
    assert repaired["data"]["headline"] == "Fixed"
    assert [a["status"] for a in repaired["snapshot"]["attempts"]] == ["failed", "ok"]
    assert fake.body(1)["model"] == "openai/gpt-4.1"
    assert failed.status_code == 502
    assert failed.json()["snapshot"]["failure"] == "No credit"
    assert unknown.status_code == 400


def test_model_lab_asks_each_model_directly_and_reports_misses(openrouter_key):
    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        if model == "bad/model":
            return httpx.Response(404, json={"error": {"message": "No such model"}})
        return reply(json.dumps({"answer": "" if model == "empty/model" else f"{model} says yes"}))

    fake = FakeHttp(handler)
    with client(fake) as api:
        body = api.post(
            "/v1/lab",
            json={"prompt": "Is it sunny?", "models": ["openai/gpt-5.5", "bad/model", "empty/model", "openai/gpt-5.5"]},
        ).json()
        too_many = api.post("/v1/lab", json={"prompt": "Is it sunny?", "models": ["a/1", "a/2", "a/3", "a/4"]})
    answers = {a["model"]: a for a in body["answers"]}
    assert list(answers) == ["openai/gpt-5.5", "bad/model", "empty/model"]
    assert answers["openai/gpt-5.5"]["answer"] == "openai/gpt-5.5 says yes"
    assert answers["bad/model"]["answer"] is None and "No such model" in answers["bad/model"]["failure"]
    assert answers["empty/model"]["failure"] == "The model returned an empty answer."
    assert all(json.loads(r.content)["response_format"] == {"type": "json_object"} for r in fake.requests)
    assert too_many.status_code == 422


def test_model_lab_needs_an_openrouter_key():
    with client() as api:
        assert api.post("/v1/lab", json={"prompt": "Is it sunny?", "models": ["openai/gpt-5.5"]}).status_code == 503


def test_followups_answer_or_fall_back_to_the_apps_own_answer(openrouter_key):
    fake = FakeHttp(
        [reply('{"answer":"Generated answer."}'), lambda _r: httpx.Response(500, json={"error": {"message": "down"}})]
    )
    body = {
        "question": "What would change your mind?",
        "fallbackAnswer": "Deterministic answer.",
        "context": {"subject": "Recess"},
    }
    with client() as api:
        mocked = api.post("/v1/followups", json=body).json()
        short = api.post("/v1/followups", json={**body, "question": "Why"})
    with client(fake) as api:
        live = api.post("/v1/followups", json={**body, "config": {"enableMockLlm": False, "llmMaxAttempts": 1}}).json()
        down = api.post("/v1/followups", json={**body, "config": {"enableMockLlm": False, "llmMaxAttempts": 1}}).json()
    assert mocked == {"answer": "Deterministic answer.", "generated": False, "snapshot": mocked["snapshot"]}
    assert short.status_code == 422
    assert live["answer"] == "Generated answer." and live["generated"] is True
    prompt = json.loads(fake.body(0)["messages"][1]["content"].split("Draft context JSON:\n", 1)[1])
    assert prompt == {
        "question": "What would change your mind?",
        "subject": "Recess",
        "answer": "Deterministic answer.",
    }
    assert fake.body(0)["messages"][1]["content"].startswith("Role: follow-up answer")
    assert down["answer"] == "Deterministic answer." and down["generated"] is False and "down" in down["failure"]


# -------------------------------------------------------------- contracts


def test_schema_registry_serves_and_validates_every_contract():
    with client() as api:
        names = api.get("/v1/schemas").json()["schemas"]
        summary_schema = api.get("/v1/schemas/finalSummaryOutput").json()["jsonSchema"]
        ok = api.post(
            "/v1/schemas/finalSummaryOutput/validate",
            json={"data": {"headline": "H" * 121, "recommendation": "R" * 321, "confidence": 80}},
        ).json()
        bad = api.post(
            "/v1/schemas/finalSummaryOutput/validate",
            json={"data": {"headline": "H", "recommendation": "R", "confidence": 101}},
        ).json()
        turn = api.post(
            "/v1/schemas/debateTurnOutput/validate",
            json={
                "data": {
                    "turns": [{"round": "opening", "agentId": "a", "agentName": "A", "side": "pro", "content": "Hi."}]
                }
            },
        ).json()
        assert api.get("/v1/schemas/nope").status_code == 404
    for name in [
        "debateRequest",
        "followupRequest",
        "feedbackRequest",
        "scoutOutput",
        "claimOutput",
        "debateTurnOutput",
        "judgeScorecardOutput",
        "finalSummaryOutput",
        "followupOutput",
        "consensusSummaryOutput",
        "panelChairOutput",
        "debateRun",
        "runCheckpoint",
    ]:
        assert name in names
    assert "strongestPro" in summary_schema["properties"]
    assert ok["valid"] is True and ok["data"]["strongestPro"] == []
    assert bad["valid"] is False and bad["issues"][0]["path"] == ["confidence"]
    assert turn["data"]["turns"][0]["claimIds"] == []


def test_reference_endpoints():
    with client() as api:
        framed = api.post(
            "/v1/frame", json={"subject": "Is Carl Jung's work more influential than Sigmund Freud's?"}
        ).json()["framed"]
        panel = api.post(
            "/v1/frame", json={"subject": "Resolved:  How should we hire?", "mode": "advisory_panel"}
        ).json()["framed"]
        invalid = api.post("/v1/frame", json={"subject": "AI"})
        options = api.get("/v1/model-options?include=openai/gpt-4o-mini,custom/thing").json()
        available = api.get("/v1/models").json()["models"]
        known = api.get("/v1/models?include=known").json()["models"]
        one = api.get("/v1/models/moonshotai/kimi-k3").json()["model"]
        missing = api.get("/v1/models/unknown/model")
        config = api.get("/v1/config").json()
        notes = api.get("/v1/product-notes").json()["productNotes"]
        workflow = api.get("/v1/workflow").json()
    assert framed == {
        "subject": "Is Carl Jung's work more influential than Sigmund Freud's?",
        "resolution": "Carl Jung's work is more influential than Sigmund Freud's.",
        "topicKind": "comparison",
        "highStakes": None,
    }
    assert panel["resolution"] == "How should we hire?"
    assert invalid.status_code == 422
    assert options["defaults"] == {
        "yes": "google/gemini-2.5-flash",
        "no": "google/gemini-2.5-flash",
        "judge": "openai/gpt-4.1",
    }
    labels = {o["id"]: o["label"] for o in options["options"]}
    assert labels["openai/gpt-4o-mini"] == "GPT-4o mini"
    assert labels["custom/thing"] == "Thing"
    assert len(known) == 15 and len(available) < len(known)
    assert one["compatibility"] == "experimental"
    assert missing.status_code == 404
    assert config["config"]["enableMockLlm"] is True
    assert config["providers"] == {"openrouter": False, "tavily": False, "brave": False}
    assert config["liveApiToggleAvailable"] is True
    assert [r["id"] for r in config["roster"]] == [
        "polyvise-quick",
        "polyvise-deep",
        "polyvise-yes",
        "polyvise-no",
        "polyvise-judge",
    ]
    assert [n["id"] for n in notes] == ["note-debate-showcase", "note-model-lab"]
    assert workflow["steps"][0] == "frame"


def test_seed_records_and_feedback_records():
    with client() as api:
        record = api.post(
            "/v1/records?debateId=debate_seed", json={"subject": " Should I change my medication dose? "}
        ).json()["record"]
        feedback = api.post(
            "/v1/feedback",
            json={"app": "debatefrog", "message": "  Love it ", "debateId": "debate_1", "metadata": {"a": 1}},
        ).json()["feedback"]
        empty = api.post("/v1/feedback", json={"message": "   "})
    assert record["id"] == "debate_seed"
    assert record["subject"] == "Should I change my medication dose?"
    assert record["status"] == "queued" and record["mode"] == "hybrid_council"
    assert record["highStakes"]["category"] == "medical"
    assert record["followups"] == [] and len(record["productNotes"]) == 2
    assert feedback["app"] == "debatefrog" and feedback["message"] == "Love it" and feedback["metadata"] == {"a": 1}
    assert feedback["id"].startswith("feedback_")
    assert empty.status_code == 422
    assert empty.json()["issues"][0]["message"] == "Feedback cannot be empty."


def test_envelope_and_flatten_round_trip_a_stored_run():
    with client() as api:
        run = api.post("/v1/runs", json={"request": RECESS}).json()["run"]
        envelope = api.post("/v1/runs/envelope", json={"run": run}).json()["run"]
        flat = api.post("/v1/runs/flatten", json={"run": envelope}).json()["run"]
        consensus = api.post(
            "/v1/runs", json={"request": {"subject": "Should we ship on Friday?", "mode": "consensus"}}
        ).json()["run"]
        not_flat = api.post("/v1/runs/flatten", json={"run": consensus})
    assert envelope["result"]["mode"] == "hybrid_council"
    assert flat == run
    assert not_flat.status_code == 422


def test_publishing_manifests():
    with client() as api:
        artifacts = api.get("/v1/publishing/default-artifacts/2026-05-15").json()["artifacts"]
        manifest = api.post(
            "/v1/publishing/manifests",
            json={"runDate": "2026-05-15", "provider": "cloudflare", "generatedAt": "2026-05-15T08:00:00.000Z"},
        ).json()["manifest"]
        invalid = api.post("/v1/publishing/manifests", json={"runDate": "05/15/2026", "provider": "google_cloud"})
    assert [a["kind"] for a in artifacts] == ["manifest", "full_state", "summary", "report"]
    assert manifest["currentPointer"] == "daily/2026-05-15/manifest.json"
    assert manifest["artifacts"] == artifacts
    assert invalid.status_code == 422


def test_dev_live_api_opt_in_only_applies_outside_production():
    request = DebateRequest(subject="Should we ship?", dev_options={"liveApis": True})
    dev = config_for_run(request, None, ApiSettings())
    prod = config_for_run(request, None, ApiSettings(production=True))
    assert (dev.evidence_provider, dev.enable_mock_llm, dev.allow_deterministic_fallbacks) == ("tavily", False, False)
    assert prod.evidence_provider == "brave"


def test_run_config_layers_overrides_then_request_model_slots():
    request = DebateRequest(subject="Should we ship?", models={"quick": "a/quick", "judge": "a/judge"})
    from polyvise_api.api.models import RuntimeConfigOverrides

    config = config_for_run(
        request,
        RuntimeConfigOverrides(judge_model="b/judge", llm_max_tokens=8192, use_strict_json_schema=True),
        ApiSettings(),
    )
    assert config.judge_model == "a/judge"
    assert config.yes_model == "a/quick"
    assert config.llm_max_tokens == 8192 and config.use_strict_json_schema is True
