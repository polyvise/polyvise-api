"""Port of polyvise-core `tests/provider-budget.test.ts`, plus the provider
retry contracts polyvise-ai (`provider-recovery.test.ts`) and debatefrog
(`provider-retries.test.ts`) rely on."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated

import httpx
import pytest
from pydantic import Field, ValidationError

from helpers import FakeHttp, error_response, reply
from polyvise_api.core.base import CamelModel
from polyvise_api.core.config import load_debate_runtime_config
from polyvise_api.core.execution import generate_structured
from polyvise_api.core.llm import LlmProviderFailure, LlmRequest, OpenRouterLlmProvider
from polyvise_api.core.schema import FinalSummaryOutput

pytestmark = pytest.mark.anyio

CONFIG = load_debate_runtime_config({}).with_(
    llm_max_attempts=3,
    llm_timeout_ms=20,
    llm_max_tokens=8192,
    api_retry_base_delay_ms=1,
    use_strict_json_schema=True,
    allow_deterministic_fallbacks=False,
)


class Answer(CamelModel):
    answer: Annotated[str, Field(min_length=1)]


def provider(fake: FakeHttp, config=CONFIG) -> OpenRouterLlmProvider:
    return OpenRouterLlmProvider(config, "test-key", transport=fake.transport)


async def generate(fake: FakeHttp):
    return await generate_structured(
        provider(fake), "test", "answer", {"answer": "fallback"}, Answer, CONFIG, "Answer the question."
    )


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404])
async def test_does_not_retry_permanent_http_errors_in_another_format(status: int):
    fake = FakeHttp(lambda _r: error_response(status))
    with pytest.raises(LlmProviderFailure):
        await generate(fake)
    assert fake.calls == 1


async def test_shares_three_calls_across_transport_errors_validation_and_repair():
    fake = FakeHttp([error_response(503), reply('{"answer":4}'), reply('{"answer":"Fixed"}')])
    result = await generate(fake)
    assert fake.calls == 3
    repair = fake.body(2)["messages"][1]["content"]
    assert 'Rejected output: {"answer":4}' in repair
    assert "Validation errors:" in repair
    assert [a.status for a in result.snapshot.attempts] == ["failed", "failed", "ok"]
    assert result.snapshot.prompt_tokens == 20
    assert result.snapshot.estimated_cost_usd == pytest.approx(0.02)


async def test_does_not_multiply_budgets_when_validation_keeps_failing():
    fake = FakeHttp(lambda _r: reply('{"answer":4}'))
    with pytest.raises(LlmProviderFailure) as caught:
        await generate(fake)
    assert fake.calls == 3
    assert len(caught.value.snapshot.attempts) == 3
    assert caught.value.snapshot.completion_tokens == 15


async def test_switches_format_only_for_schema_support_errors():
    fake = FakeHttp(
        [error_response(400, "json_schema is not supported"), reply('{"answer":4}'), reply('{"answer":"Fixed"}')]
    )
    result = await generate(fake)
    assert len(result.snapshot.attempts) == 3
    assert fake.body(1)["response_format"]["type"] == "json_object"


async def test_grows_output_room_only_for_truncation():
    fake = FakeHttp([reply('{"answer":', "length"), reply('{"answer":'), reply('{"answer":"Fixed"}')])
    result = await generate(fake)
    assert [b["max_tokens"] for b in fake.bodies()] == [8192, 16384, 16384]
    assert result.snapshot.estimated_cost_usd == pytest.approx(0.03)


async def test_stops_instead_of_hammering_a_provider_with_a_long_retry_after():
    fake = FakeHttp(lambda _r: error_response(429, "wait", {"Retry-After": "60"}))
    with pytest.raises(LlmProviderFailure, match="wait"):
        await generate(fake)
    assert fake.calls == 1


async def test_bounds_timed_out_requests_without_restarting_in_another_format():
    async def hang(_request):
        await asyncio.sleep(10)

    fake = FakeHttp(hang)
    with pytest.raises(LlmProviderFailure, match="timed out"):
        await generate(fake)
    assert fake.calls == 3


@pytest.mark.parametrize(
    "raw",
    [
        json.dumps({"error": {"message": "Invalid schema for response_format: required must include all properties."}}),
        {"error": {"message": "json_schema is unsupported"}},
        "structured output is unsupported",
    ],
)
async def test_recognizes_wrapped_schema_errors_without_exposing_raw_metadata(raw):
    fake = FakeHttp(
        [
            httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Provider returned error",
                        "metadata": {"raw": raw, "flagged_input": "private input"},
                    }
                },
            ),
            reply('{"answer":"Fixed"}'),
        ]
    )
    result = await generate(fake)
    assert fake.calls == 2
    assert fake.body(1)["response_format"]["type"] == "json_object"
    assert result.snapshot.attempts[0].message == "Provider rejected the requested JSON schema."
    assert "private input" not in result.snapshot.model_dump_json()


@pytest.mark.parametrize("status", [401, 402, 403])
async def test_does_not_format_retry_wrapped_authorization_or_quota_errors(status: int):
    fake = FakeHttp(
        lambda _r: httpx.Response(
            status,
            json={
                "error": {
                    "message": "Provider returned error",
                    "metadata": {"raw": {"error": {"message": "Not authorized for response_format"}}},
                }
            },
        )
    )
    with pytest.raises(LlmProviderFailure):
        await generate(fake)
    assert fake.calls == 1


async def test_does_not_mistake_echoed_inputs_for_schema_errors():
    fake = FakeHttp(
        lambda _r: httpx.Response(
            400,
            json={
                "error": {
                    "message": "Provider returned error",
                    "metadata": {"raw": {"error": {"message": "Invalid model"}, "input": "response_format"}},
                }
            },
        )
    )
    with pytest.raises(LlmProviderFailure, match="Provider returned error"):
        await generate(fake)
    assert fake.calls == 1


@pytest.mark.parametrize("code", [401, 429])
async def test_uses_the_embedded_error_code_when_http_200_carries_an_error(code: int):
    fake = FakeHttp(lambda _r: httpx.Response(200, json={"error": {"message": "Provider failed", "code": code}}))
    with pytest.raises(LlmProviderFailure, match="Provider failed"):
        await generate(fake)
    assert fake.calls == (1 if code == 401 else 3)


# ------------------------------------------------- consumer provider contracts


async def test_polyvise_ai_retries_clipped_and_malformed_json_with_growing_budgets():
    """polyvise-ai `provider-recovery.test.ts`."""
    fake = FakeHttp(
        [
            httpx.Response(
                200, json={"choices": [{"finish_reason": "length", "message": {"content": '{"answer":"cut'}}]}
            ),
            httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": '{"answer":'}}]}),
            httpx.Response(
                200, json={"choices": [{"finish_reason": "stop", "message": {"content": '{"answer":"complete"}'}}]}
            ),
        ]
    )
    config = load_debate_runtime_config().with_(
        llm_max_tokens=8192, llm_max_attempts=3, api_retry_base_delay_ms=1, use_strict_json_schema=False
    )
    result = await provider(fake, config).generate_structured(
        LlmRequest(role="stance scout", schema_name="test", prompt="test")
    )
    assert result.data == {"answer": "complete"}
    # The published @polyvise/core 0.4.1 doubled the budget on every retry
    # ([8192, 16384, 32768]); 0.4.2 grows it only after truncation, which is
    # the behaviour this service implements.
    assert [b["max_tokens"] for b in fake.bodies()] == [8192, 16384, 16384]
    assert [a.status for a in result.snapshot.attempts] == ["failed", "failed", "ok"]


def test_polyvise_ai_accepts_a_full_recommendation_while_validating_confidence():
    output = {"headline": "H" * 121, "recommendation": "R" * 321, "confidence": 80}
    FinalSummaryOutput.model_validate(output)
    with pytest.raises(ValidationError):
        FinalSummaryOutput.model_validate({**output, "confidence": 101})


DEBATEFROG_CONFIG = load_debate_runtime_config().with_(
    llm_max_attempts=3, api_retry_base_delay_ms=1, use_strict_json_schema=False
)


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 422])
async def test_debatefrog_does_not_retry_http_status_or_switch_formats(status: int):
    fake = FakeHttp(lambda _r: error_response(status))
    with pytest.raises(LlmProviderFailure):
        await provider(fake, DEBATEFROG_CONFIG).generate_structured(
            LlmRequest(role="opening round", schema_name="x", prompt="{}")
        )
    assert fake.calls == 1


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503])
async def test_debatefrog_retries_transient_http_status_after_a_delay(status: int):
    fake = FakeHttp([error_response(status), reply('{"ok":true}')])
    result = await provider(fake, DEBATEFROG_CONFIG).generate_structured(
        LlmRequest(role="opening round", schema_name="x", prompt="{}")
    )
    assert result.data == {"ok": True}
    assert fake.calls == 2


async def test_debatefrog_honors_cores_remaining_call_budget():
    fake = FakeHttp(lambda _r: error_response(503))
    with pytest.raises(LlmProviderFailure):
        await provider(fake, DEBATEFROG_CONFIG).generate_structured(
            LlmRequest(role="opening round", schema_name="x", prompt="{}", max_attempts=1)
        )
    assert fake.calls == 1
