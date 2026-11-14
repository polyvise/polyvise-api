"""Provider composition for HTTP callers.

In-process TypeScript apps inject their own `LlmProvider` objects. Over HTTP
that isn't possible, so the service offers the same seams as data:

* `routing`       — per-role model choice (Debatefrog's per-round models).
* `promptPolicy`  — prompt additions applied to every call (Polyvise's
                    terminology rule, Debatefrog's audience rules).
* `callback`      — delegate each call to an app-owned endpoint, for product
                    logic that cannot be expressed as data (e.g. semantic
                    output validation and repair).
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlparse

import httpx

from ..core.base import js_stringify
from ..core.config import DebateRuntimeConfig
from ..core.llm import (
    LlmProvider,
    LlmProviderFailure,
    LlmRequest,
    LlmResult,
    MockLlmProvider,
    OpenRouterLlmProvider,
    ProviderTimeoutError,
)
from ..core.types import ModelSnapshot
from .models import CallbackProvider, ModelRouting, PromptPolicy, ProviderOptions


class ProviderConfigurationError(ValueError):
    """The caller asked for a provider setup this service will not run."""


class RoutedLlmProvider:
    def __init__(self, inner: LlmProvider, routing: ModelRouting):
        self.inner = inner
        self.routing = routing
        self.name = inner.name
        self.configured = inner.configured

    def routed_model(self, role: str) -> str | None:
        normalized = role.lower()
        for rule in self.routing.rules:
            if any(term.lower() in normalized for term in rule.contains):
                return rule.model
        return self.routing.default_model

    def model_for_role(self, role: str) -> str:
        return self.routed_model(role) or self.inner.model_for_role(role)

    async def generate_structured(self, request: LlmRequest) -> LlmResult:
        model = request.model or self.routed_model(request.role)
        if model and model != request.model:
            request = request.model_copy(update={"model": model})
        return await self.inner.generate_structured(request)


class PromptPolicyProvider:
    def __init__(self, inner: LlmProvider, policy: PromptPolicy):
        self.inner = inner
        self.policy = policy
        self.name = inner.name
        self.configured = inner.configured

    def model_for_role(self, role: str) -> str:
        return self.inner.model_for_role(role)

    async def generate_structured(self, request: LlmRequest) -> LlmResult:
        return await self.inner.generate_structured(
            request.model_copy(update={"prompt": apply_prompt_policy(request.prompt, request.schema_name, self.policy)})
        )


def apply_prompt_policy(prompt: str, schema_name: str, policy: PromptPolicy) -> str:
    try:
        parsed = json.loads(prompt)
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        extras = [value for value in policy.fields.values() if isinstance(value, str)]
        return "\n\n".join([prompt, *extras]) if extras else prompt

    if policy.append_rules or policy.remove_rules_starting_with or policy.rules_by_schema or policy.rules_by_round:
        existing = parsed.get("rules") if isinstance(parsed.get("rules"), list) else []
        kept = [
            rule
            for rule in existing
            if not (
                isinstance(rule, str) and any(rule.startswith(prefix) for prefix in policy.remove_rules_starting_with)
            )
        ]
        round_name = parsed.get("round")
        parsed["rules"] = [
            *kept,
            *policy.append_rules,
            *policy.rules_by_schema.get(schema_name, []),
            *(policy.rules_by_round.get(round_name, []) if isinstance(round_name, str) else []),
        ]
    parsed.update(policy.fields)
    return js_stringify(parsed, indent=2)


class CallbackLlmProvider:
    """POSTs each `LlmRequest` (camelCase JSON) to an app endpoint.

    The endpoint answers `200 {"data": ..., "snapshot": ModelSnapshot}`, or a
    non-2xx `{"error": "...", "snapshot"?: ModelSnapshot}` to report a failure.
    """

    name = "callback"
    configured = True

    def __init__(
        self, spec: CallbackProvider, config: DebateRuntimeConfig, transport: httpx.AsyncBaseTransport | None = None
    ):
        self.spec = spec
        self.config = config
        self.transport = transport

    def model_for_role(self, role: str) -> str:
        return "callback"

    async def generate_structured(self, request: LlmRequest) -> LlmResult:
        attempts = request.max_attempts or self.config.llm_max_attempts
        timeout = (self.spec.timeout_ms or self.config.llm_timeout_ms * max(1, attempts)) / 1000
        try:
            async with httpx.AsyncClient(transport=self.transport, timeout=timeout) as client:
                response = await client.post(
                    self.spec.url,
                    content=js_stringify(request),
                    headers={"Content-Type": "application/json", **self.spec.headers},
                )
        except httpx.TimeoutException as error:
            raise ProviderTimeoutError("AI model request timed out.") from error
        try:
            payload: Any = response.json()
        except ValueError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        if 200 <= response.status_code < 300 and "data" in payload and isinstance(payload.get("snapshot"), dict):
            return LlmResult(data=payload["data"], snapshot=ModelSnapshot.model_validate(payload["snapshot"]))
        message = str(payload.get("error") or f"Callback provider failed with {response.status_code}.")
        if isinstance(payload.get("snapshot"), dict):
            raise LlmProviderFailure(message, ModelSnapshot.model_validate(payload["snapshot"]))
        raise RuntimeError(message)


def build_provider(
    config: DebateRuntimeConfig,
    options: ProviderOptions | None,
    callback_hosts: frozenset[str],
    transport: httpx.AsyncBaseTransport | None = None,
) -> LlmProvider:
    """Default provider for `config`, wrapped in whatever the caller asked for."""
    provider: LlmProvider
    if options and options.callback:
        host = (urlparse(options.callback.url).hostname or "").lower()
        if not callback_hosts or host not in callback_hosts:
            raise ProviderConfigurationError(
                f"Callback host '{host}' is not allowed. Add it to POLYVISE_API_CALLBACK_HOSTS."
            )
        provider = CallbackLlmProvider(options.callback, config, transport)
    elif config.enable_mock_llm:
        provider = MockLlmProvider()
    else:
        provider = OpenRouterLlmProvider(config, transport=transport)
    if options and options.routing and (options.routing.rules or options.routing.default_model):
        provider = RoutedLlmProvider(provider, options.routing)
    if options and options.prompt_policy:
        provider = PromptPolicyProvider(provider, options.prompt_policy)
    return provider
