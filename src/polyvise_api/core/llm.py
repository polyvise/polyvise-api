"""LLM provider contract and adapters (`src/providers/llm.ts`)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, runtime_checkable

import httpx

from .base import CamelModel, Opt, js_stringify
from .config import DebateRuntimeConfig, load_debate_runtime_config
from .types import ModelCallAttempt, ModelSnapshot

logger = logging.getLogger("polyvise.llm")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class LlmRequest(CamelModel):
    role: str
    #: Shared HTTP-call budget remaining, including output repair.
    max_attempts: int | None = Opt()
    prompt: str
    schema_name: str
    json_schema: dict[str, Any] | None = Opt()
    fallback: Any = Opt()
    session_id: str | None = Opt()
    #: Call this exact model instead of the one the role would route to.
    model: str | None = Opt()


@dataclass
class LlmResult:
    data: Any
    snapshot: ModelSnapshot


@runtime_checkable
class LlmProvider(Protocol):
    name: str
    configured: bool

    async def generate_structured(self, request: LlmRequest) -> LlmResult: ...

    def model_for_role(self, role: str) -> str:
        """The model id that would be used for a role, before any call is made."""
        ...


class LlmProviderFailure(Exception):
    """A provider gave up. Carries the snapshot of every billed/failed attempt."""

    def __init__(self, message: str, snapshot: ModelSnapshot):
        super().__init__(message)
        self.message = message
        self.snapshot = snapshot


def now_ms() -> float:
    return time.monotonic() * 1000


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value, flags=re.I).lower()


def snapshot_id(prefix: str, request: LlmRequest) -> str:
    """Unique per role — and per model when a caller overrides the model."""
    base = f"{prefix}-{_slug(request.role)}"
    return f"{base}-{_slug(request.model)}" if request.model else base


def create_default_llm_provider(config: DebateRuntimeConfig | None = None) -> LlmProvider:
    config = config or load_debate_runtime_config()
    if config.enable_mock_llm:
        return MockLlmProvider()
    return OpenRouterLlmProvider(config)


class MockLlmProvider:
    """Deterministic development provider: echoes the caller's fallback."""

    name = "mock"
    configured = True

    async def generate_structured(self, request: LlmRequest) -> LlmResult:
        data = request.fallback if request.fallback is not None else json.loads(request.prompt)
        return LlmResult(
            data=data,
            snapshot=ModelSnapshot(
                id=snapshot_id("mock", request),
                provider="local",
                model="deterministic-template",
                role=request.role,
                configured=True,
                latency_ms=0,
                prompt_tokens=len(request.prompt) / 4,
                completion_tokens=0,
                estimated_cost_usd=0,
            ),
        )

    def model_for_role(self, role: str) -> str:
        return "deterministic-template"


# ----------------------------------------------------------------- OpenRouter


class ProviderSyntaxError(Exception):
    """Malformed JSON from the provider (JS `SyntaxError`)."""


class TruncatedOutputError(ProviderSyntaxError):
    pass


class ProviderNetworkError(Exception):
    """Transport failure (JS `TypeError` from fetch)."""


class ProviderTimeoutError(Exception):
    """The request exceeded `llmTimeoutMs` (JS `AbortError`)."""


class OpenRouterRequestError(Exception):
    def __init__(self, message: str, status: int, retry_after_ms: float | None = None, schema_rejected: bool = False):
        super().__init__(message)
        self.status = status
        self.retry_after_ms = retry_after_ms
        self.schema_rejected = schema_rejected


def model_for_role_from_config(config: DebateRuntimeConfig, role: str) -> str:
    normalized = role.lower()
    if "pro advocate" in normalized:
        return config.yes_model
    if "con advocate" in normalized:
        return config.no_model
    # "chair" joins the judge slot: it weighs everything else and writes the verdict.
    if any(term in normalized for term in ("judge", "summary", "scorecard", "chair")):
        return config.judge_model
    # Panel advice and consensus positions are the reasoning-heavy steps of
    # their modes, so they route to the deep slot alongside claims.
    if (
        "claim" in normalized
        or "rebuttal" in normalized
        or "consensus agent" in normalized
        or normalized.startswith("panel ")
    ):
        return config.deep_model
    return config.quick_model


class OpenRouterLlmProvider:
    name = "openrouter"

    def __init__(
        self,
        config: DebateRuntimeConfig | None = None,
        api_key: str | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.config = config or load_debate_runtime_config()
        self.api_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        self.configured = bool(os.environ.get("OPENROUTER_API_KEY") or api_key)
        self._client = client
        self._transport = transport
        self._json_object_models: set[str] = set()

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(transport=self._transport, timeout=None)
        return self._client

    async def generate_structured(self, request: LlmRequest) -> LlmResult:
        model = (request.model or "").strip() or self.model_for_role(request.role)
        started = now_ms()
        attempts: list[ModelCallAttempt] = []

        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required when POLYVISE_ENABLE_MOCK_LLM=false.")

        use_json_schema = (
            self.config.use_strict_json_schema and bool(request.json_schema) and model not in self._json_object_models
        )
        requested_budget = request.max_attempts if request.max_attempts is not None else self.config.llm_max_attempts
        budget = max(1, int(min(self.config.llm_max_attempts, requested_budget)))
        max_tokens = self.config.llm_max_tokens
        last_error: Exception | None = None
        usage: dict[str, float] = {}

        def record_usage(value: Any) -> None:
            if not isinstance(value, dict):
                return
            if value.get("prompt_tokens") is not None:
                usage["prompt_tokens"] = usage.get("prompt_tokens", 0) + value["prompt_tokens"]
            if value.get("completion_tokens") is not None:
                usage["completion_tokens"] = usage.get("completion_tokens", 0) + value["completion_tokens"]
            if value.get("cost") is not None:
                usage["estimated_cost_usd"] = usage.get("estimated_cost_usd", 0) + value["cost"]

        for attempt in range(1, budget + 1):
            mode = "json_schema" if use_json_schema else "json_object"
            attempt_started = now_ms()
            try:
                result = await self._complete(request, model, started, use_json_schema, max_tokens, record_usage)
                attempts.append(
                    ModelCallAttempt(attempt=attempt, mode=mode, status="ok", duration_ms=now_ms() - attempt_started)
                )
                snapshot = result.snapshot.model_copy(update={**usage, "attempts": list(attempts)})
                return LlmResult(data=result.data, snapshot=snapshot)
            except Exception as error:  # noqa: BLE001 - mirrors the JS catch-all
                last_error = error
                duration_ms = now_ms() - attempt_started
                attempts.append(
                    ModelCallAttempt(
                        attempt=attempt,
                        mode=mode,
                        status="failed",
                        duration_ms=duration_ms,
                        message=sanitize_provider_message(str(error)),
                    )
                )
                _log_attempt_failure(error, model, request.role, mode, attempt, duration_ms)
                # Only an explicit schema-format rejection can switch modes. Auth,
                # quota, model selection and exhausted transport retries must not
                # silently receive another full retry budget.
                schema_rejected = (
                    use_json_schema
                    and isinstance(error, OpenRouterRequestError)
                    and error.status in (400, 404, 422)
                    and error.schema_rejected
                )
                retry_after = error.retry_after_ms if isinstance(error, OpenRouterRequestError) else None
                if (
                    attempt >= budget
                    or (not schema_rejected and not is_retriable_openrouter_error(error))
                    or (retry_after or 0) > 5000
                ):
                    break
                if schema_rejected:
                    use_json_schema = False
                    self._json_object_models.add(model)
                if isinstance(error, TruncatedOutputError):
                    max_tokens = min(32768, max_tokens * 2)
                await asyncio.sleep(
                    min(5000, max(retry_after or 0, self.config.api_retry_base_delay_ms * attempt)) / 1000
                )

        message = sanitize_provider_message(str(last_error)) if last_error else "AI model request failed."
        raise LlmProviderFailure(
            message,
            ModelSnapshot(
                id=snapshot_id("openrouter", request),
                provider="openrouter",
                model=model,
                role=request.role,
                configured=True,
                latency_ms=now_ms() - started,
                failure=message,
                attempts=attempts,
                **usage,
            ),
        )

    async def _complete(
        self,
        request: LlmRequest,
        model: str,
        started: float,
        use_json_schema: bool,
        max_tokens: int,
        record_usage: Any,
    ) -> LlmResult:
        user_content = "\n\n".join(
            [
                f"Role: {request.role}",
                f"Schema name: {request.schema_name}",
                f"Required JSON Schema:\n{js_stringify(request.json_schema, indent=2)}"
                if request.json_schema
                else "Required JSON Schema: Return the requested JSON object.",
                f"Draft context JSON:\n{request.prompt}",
            ]
        )
        body: dict[str, Any] = {"model": model}
        if request.session_id:
            body["session_id"] = sanitize_openrouter_session_id(request.session_id)
        body.update(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are one step in a structured multi-agent debate workflow. Return exactly one valid "
                            "JSON object matching the requested schema. Do not include markdown. Use enum values "
                            "exactly as written."
                        ),
                    },
                    {"role": "user", "content": user_content},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.3,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": request.schema_name, "strict": True, "schema": request.json_schema},
                }
                if use_json_schema and request.json_schema
                else {"type": "json_object"},
            }
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.environ.get("NEXT_PUBLIC_SITE_URL")
            or os.environ.get("POLYVISE_SITE_URL")
            or "http://localhost:3000",
            "X-Title": "Polyvise",
        }

        try:
            response = await asyncio.wait_for(
                self._http().post(OPENROUTER_URL, content=js_stringify(body), headers=headers),
                timeout=self.config.llm_timeout_ms / 1000,
            )
        except (TimeoutError, httpx.TimeoutException) as error:
            raise ProviderTimeoutError("AI model request timed out.") from error
        except httpx.TransportError as error:
            raise ProviderNetworkError(str(error) or "Network request failed.") from error

        try:
            payload = response.json()
            if not isinstance(payload, dict):
                payload = {}
        except ValueError:
            payload = {}

        record_usage(payload.get("usage"))
        error_payload = payload.get("error") if isinstance(payload.get("error"), dict) else None
        ok = 200 <= response.status_code < 300
        if not ok or payload.get("error"):
            error_payload = error_payload or {}
            metadata = error_payload.get("metadata") if isinstance(error_payload.get("metadata"), dict) else {}
            schema_rejected = is_schema_rejection(error_payload.get("message")) or is_schema_rejection(
                metadata.get("raw")
            )
            code = error_payload.get("code")
            status = (
                code if ok and isinstance(code, (int, float)) and not isinstance(code, bool) else response.status_code
            )
            raise OpenRouterRequestError(
                "Provider rejected the requested JSON schema."
                if schema_rejected
                else error_payload.get("message") or f"OpenRouter request failed with {status}.",
                int(status),
                retry_after_ms(response.headers.get("retry-after")),
                schema_rejected,
            )

        choices = payload.get("choices") or []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}
        if choice.get("finish_reason") == "length":
            raise TruncatedOutputError("Model response exceeded the output token budget.")
        message = choice.get("message") or {}
        content = message.get("content")
        if not content:
            raise RuntimeError(message.get("refusal") or "AI model returned an empty response.")
        try:
            data = json.loads(content)
        except ValueError as error:
            raise ProviderSyntaxError(f"Invalid JSON in model response: {error}") from error

        usage = payload.get("usage") or {}
        return LlmResult(
            data=data,
            snapshot=ModelSnapshot(
                id=snapshot_id("openrouter", request),
                provider="openrouter",
                model=model,
                role=request.role,
                configured=True,
                latency_ms=now_ms() - started,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                estimated_cost_usd=usage.get("cost"),
            ),
        )

    def model_for_role(self, role: str) -> str:
        return model_for_role_from_config(self.config, role)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()


def retry_after_ms(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
        return max(0.0, seconds * 1000)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, when.timestamp() * 1000 - time.time() * 1000)


_SCHEMA_REJECTION = re.compile(r"json.?schema|response[_ ]format|structured output", re.I)


def is_schema_rejection(raw: Any) -> bool:
    """Inspect only the upstream error message, never echoed inputs or arbitrary metadata."""
    if isinstance(raw, str):
        try:
            return is_schema_rejection(json.loads(raw))
        except ValueError:
            pass
        return bool(_SCHEMA_REJECTION.search(raw))
    if not isinstance(raw, dict):
        return False
    error = raw.get("error")
    message = error.get("message") if isinstance(error, dict) else None
    if message is None:
        message = raw.get("message")
    return isinstance(message, str) and bool(_SCHEMA_REJECTION.search(message))


def is_retriable_openrouter_error(error: BaseException) -> bool:
    if isinstance(error, OpenRouterRequestError):
        return error.status in (408, 409, 429) or error.status >= 500
    return isinstance(error, (ProviderSyntaxError, ProviderNetworkError, ProviderTimeoutError)) or (
        "empty response" in str(error)
    )


def classify_openrouter_failure(error: BaseException) -> str:
    if isinstance(error, OpenRouterRequestError):
        if error.status == 408:
            return "timeout"
        if error.status == 409:
            return "upstream conflict"
        if error.status == 429:
            return "rate limited"
        if error.status in (401, 403):
            return "provider authorization or quota error"
        if error.status >= 500:
            return "upstream service error"
        return "provider returned error"
    if isinstance(error, ProviderTimeoutError):
        return "timeout"
    if isinstance(error, ProviderSyntaxError):
        return "invalid JSON"
    if isinstance(error, ProviderNetworkError):
        return "network error"
    return "unknown provider error"


def _log_attempt_failure(
    error: BaseException, model: str, role: str, mode: str, attempt: int, duration_ms: float
) -> None:
    logger.warning(
        "[polyvise.llm.attempt_failed] %s",
        {
            "attempt": attempt,
            "durationMs": round(duration_ms),
            "mode": mode,
            "model": model,
            "role": role,
            "status": error.status if isinstance(error, OpenRouterRequestError) else None,
            "retriable": is_retriable_openrouter_error(error),
            "reason": classify_openrouter_failure(error),
            "message": sanitize_provider_message(str(error)),
        },
    )


def sanitize_provider_message(message: str) -> str:
    message = re.sub(r"https://openrouter\.ai/workspaces/[^\s\"')]+", "the provider dashboard", message)
    return re.sub(r"sk-or-v1-[a-zA-Z0-9_-]+", "[redacted-api-key]", message)


def sanitize_openrouter_session_id(session_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.:-]", "-", session_id)[:256]
