"""Runtime configuration (`src/debate/config.ts`).

Reads the same `POLYVISE_*` environment variables, with the same defaults, as
the TypeScript library, so a deployment can switch implementations without
touching its environment.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Literal

from .base import CamelModel
from .catalog import get_available_models, get_known_model
from .types import ModelSnapshot

EvidenceProviderName = Literal["brave", "mock", "tavily"]


class DebateRuntimeConfig(CamelModel):
    quick_model: str
    deep_model: str
    yes_model: str
    no_model: str
    judge_model: str
    max_rounds: int
    llm_timeout_ms: int
    llm_max_tokens: int
    llm_max_attempts: int
    api_retry_base_delay_ms: int
    evidence_provider: EvidenceProviderName
    enable_mock_llm: bool
    allow_deterministic_fallbacks: bool
    use_strict_json_schema: bool
    model_options: list[str]

    def with_(self, **changes: object) -> DebateRuntimeConfig:
        """Spread-style copy: `{ ...config, ...changes }`."""
        return self.model_copy(update=changes)


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def load_debate_runtime_config(env: Mapping[str, str] | None = None) -> DebateRuntimeConfig:
    env = _env(env)
    is_production = env.get("NODE_ENV") == "production" or env.get("POLYVISE_ENV") == "production"

    return DebateRuntimeConfig(
        quick_model=env.get("POLYVISE_QUICK_MODEL") or "google/gemini-2.5-flash",
        deep_model=env.get("POLYVISE_DEEP_MODEL") or "google/gemini-2.5-flash",
        yes_model=env.get("POLYVISE_YES_MODEL") or "google/gemini-2.5-flash",
        no_model=env.get("POLYVISE_NO_MODEL") or "google/gemini-2.5-flash",
        judge_model=env.get("POLYVISE_JUDGE_MODEL") or "openai/gpt-4.1",
        max_rounds=_positive_int(env.get("POLYVISE_MAX_ROUNDS"), 3),
        llm_timeout_ms=_positive_int(env.get("POLYVISE_LLM_TIMEOUT_MS"), 45000),
        llm_max_tokens=_positive_int(env.get("POLYVISE_LLM_MAX_TOKENS"), 1800),
        llm_max_attempts=_positive_int(env.get("POLYVISE_LLM_MAX_ATTEMPTS"), 3),
        api_retry_base_delay_ms=_positive_int(env.get("POLYVISE_API_RETRY_BASE_DELAY_MS"), 600),
        evidence_provider=_evidence_provider(env.get("POLYVISE_EVIDENCE_PROVIDER")),
        enable_mock_llm=(not is_production) and _boolean(env.get("POLYVISE_ENABLE_MOCK_LLM"), True),
        allow_deterministic_fallbacks=(not is_production)
        and _boolean(env.get("POLYVISE_ALLOW_DETERMINISTIC_FALLBACKS"), True),
        use_strict_json_schema=_boolean(env.get("POLYVISE_USE_STRICT_JSON_SCHEMA"), False),
        model_options=_model_options(
            env.get("POLYVISE_OPENROUTER_MODEL_OPTIONS"),
            [
                env.get("POLYVISE_YES_MODEL") or "google/gemini-2.5-flash",
                env.get("POLYVISE_NO_MODEL") or "google/gemini-2.5-flash",
                env.get("POLYVISE_JUDGE_MODEL") or "openai/gpt-4.1",
                *[model.id for model in get_available_models()],
            ],
        ),
    )


def is_production(env: Mapping[str, str] | None = None) -> bool:
    env = _env(env)
    return env.get("NODE_ENV") == "production" or env.get("POLYVISE_ENV") == "production"


def _evidence_provider(value: str | None) -> EvidenceProviderName:
    if value in ("mock", "tavily"):
        return value  # type: ignore[return-value]
    return "brave"


def _positive_int(value: str | None, fallback: int) -> int:
    """`Number.parseInt` semantics: leading digits count, anything else falls back."""
    if not value:
        return fallback
    match = re.match(r"^\s*([+-]?\d+)", value)
    if not match:
        return fallback
    parsed = int(match.group(1))
    return parsed if parsed > 0 else fallback


def _boolean(value: str | None, fallback: bool) -> bool:
    if value is None:
        return fallback
    return value in ("true", "1", "yes")


def _model_options(value: str | None, defaults: list[str]) -> list[str]:
    raw = [item.strip() for item in value.split(",") if item.strip()] if value else defaults
    return list(dict.fromkeys(raw))


def model_roster_from_config(config: DebateRuntimeConfig) -> list[ModelSnapshot]:
    def snapshot(id_: str, model: str, role: str) -> ModelSnapshot:
        return ModelSnapshot(
            id=id_, provider=infer_provider(model), model=model, role=role, configured=is_configured(model)
        )

    return [
        snapshot("polyvise-quick", config.quick_model, "stance scout and fast debate turns"),
        snapshot("polyvise-deep", config.deep_model, "claims, rebuttals, and evidence reasoning"),
        snapshot("polyvise-yes", config.yes_model, "pro-side claims and turns"),
        snapshot("polyvise-no", config.no_model, "con-side claims and turns"),
        snapshot("polyvise-judge", config.judge_model, "scorecard and final synthesis judge"),
    ]


def model_options_from_config(config: DebateRuntimeConfig) -> dict:
    options = list(dict.fromkeys([config.yes_model, config.no_model, config.judge_model, *config.model_options]))
    return {
        "defaults": {"yes": config.yes_model, "no": config.no_model, "judge": config.judge_model},
        "options": [{"id": model_id, "label": label_for_model(model_id)} for model_id in options],
    }


def label_for_model(model_id: str) -> str:
    known = get_known_model(model_id)
    if known:
        return known.label
    tail = model_id.split("/")[-1]
    label = re.sub(r"[-_]+", " ", tail)
    label = re.sub(r"\b\w", lambda match: match.group(0).upper(), label, flags=re.ASCII)
    return re.sub(r"\bGpt\b", "GPT", label, flags=re.ASCII)


def infer_provider(model: str) -> Literal["openai", "anthropic", "google", "openrouter"]:
    normalized = model.lower()
    if "claude" in normalized:
        return "anthropic"
    if "gemini" in normalized:
        return "google"
    if "/" in normalized or "openrouter" in normalized:
        return "openrouter"
    return "openai"


def is_configured(model: str) -> bool:
    provider = infer_provider(model)
    if provider == "anthropic":
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
    if provider == "google":
        return bool(os.environ.get("GOOGLE_GENERATIVE_AI_API_KEY"))
    if provider == "openrouter":
        return bool(os.environ.get("OPENROUTER_API_KEY"))
    return bool(os.environ.get("OPENAI_API_KEY"))
