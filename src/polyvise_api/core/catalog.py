"""Curated OpenRouter model catalog (`src/models/catalog.ts`)."""

from __future__ import annotations

from typing import Literal

from .base import CamelModel, Opt

ModelProvider = Literal["anthropic", "deepseek", "google", "moonshot", "openai", "xai", "zai"]
ModelSpeed = Literal["fast", "balanced", "deliberate"]
ModelTier = Literal["economy", "standard", "premium"]
ModelCompatibility = Literal["supported", "experimental"]


class AvailableModel(CamelModel):
    id: str
    label: str
    provider: ModelProvider
    speed: ModelSpeed
    tier: ModelTier
    reasoning: bool
    compatibility: ModelCompatibility
    compatibility_note: str | None = Opt()
    notes: str | None = Opt()


_KNOWN_MODELS: tuple[dict, ...] = (
    {
        "id": "openai/gpt-5.5",
        "label": "GPT-5.5",
        "provider": "openai",
        "speed": "balanced",
        "tier": "premium",
        "reasoning": True,
        "compatibility": "supported",
    },
    {
        "id": "openai/gpt-5.6-sol",
        "label": "GPT-5.6 Sol",
        "provider": "openai",
        "speed": "deliberate",
        "tier": "premium",
        "reasoning": True,
        "compatibility": "supported",
        "notes": "Deep reasoning",
    },
    {
        "id": "openai/gpt-4.1",
        "label": "GPT-4.1",
        "provider": "openai",
        "speed": "balanced",
        "tier": "standard",
        "reasoning": True,
        "compatibility": "supported",
    },
    {
        "id": "openai/gpt-4o-mini",
        "label": "GPT-4o mini",
        "provider": "openai",
        "speed": "fast",
        "tier": "economy",
        "reasoning": False,
        "compatibility": "supported",
        "notes": "Fast, economical",
    },
    {
        "id": "anthropic/claude-sonnet-5",
        "label": "Claude Sonnet 5",
        "provider": "anthropic",
        "speed": "balanced",
        "tier": "premium",
        "reasoning": True,
        "compatibility": "experimental",
        "compatibilityNote": "Returned empty content for Polyvise's production-sized scout contract on July 24, 2026.",
    },
    {
        "id": "anthropic/claude-opus-4.8",
        "label": "Claude Opus 4.8",
        "provider": "anthropic",
        "speed": "deliberate",
        "tier": "premium",
        "reasoning": True,
        "compatibility": "supported",
        "notes": "Deep reasoning",
    },
    {
        "id": "anthropic/claude-sonnet-4.6",
        "label": "Claude Sonnet 4.6",
        "provider": "anthropic",
        "speed": "balanced",
        "tier": "standard",
        "reasoning": True,
        "compatibility": "supported",
    },
    {
        "id": "google/gemini-3.5-flash",
        "label": "Gemini 3.5 Flash",
        "provider": "google",
        "speed": "fast",
        "tier": "standard",
        "reasoning": True,
        "compatibility": "experimental",
        "compatibilityNote": "Requires strict JSON Schema mode for Polyvise's production-sized scout contract.",
        "notes": "Fast",
    },
    {
        "id": "google/gemini-3.1-flash-lite",
        "label": "Gemini 3.1 Flash Lite",
        "provider": "google",
        "speed": "fast",
        "tier": "economy",
        "reasoning": False,
        "compatibility": "supported",
        "notes": "Fast, economical",
    },
    {
        "id": "google/gemini-2.5-flash",
        "label": "Gemini 2.5 Flash",
        "provider": "google",
        "speed": "fast",
        "tier": "economy",
        "reasoning": True,
        "compatibility": "supported",
        "notes": "Fast, economical",
    },
    {
        "id": "deepseek/deepseek-v4-pro",
        "label": "DeepSeek V4 Pro",
        "provider": "deepseek",
        "speed": "deliberate",
        "tier": "standard",
        "reasoning": True,
        "compatibility": "supported",
    },
    {
        "id": "deepseek/deepseek-v4-flash",
        "label": "DeepSeek V4 Flash",
        "provider": "deepseek",
        "speed": "fast",
        "tier": "economy",
        "reasoning": True,
        "compatibility": "supported",
        "notes": "Fast",
    },
    {
        "id": "x-ai/grok-4.5",
        "label": "Grok 4.5",
        "provider": "xai",
        "speed": "balanced",
        "tier": "premium",
        "reasoning": True,
        "compatibility": "supported",
    },
    {
        "id": "z-ai/glm-5.2",
        "label": "GLM 5.2",
        "provider": "zai",
        "speed": "balanced",
        "tier": "standard",
        "reasoning": True,
        "compatibility": "supported",
    },
    {
        "id": "moonshotai/kimi-k3",
        "label": "Kimi K3",
        "provider": "moonshot",
        "speed": "balanced",
        "tier": "standard",
        "reasoning": True,
        "compatibility": "experimental",
        "compatibilityNote": "Returned empty content for both production-sized scout and claim contracts on July 24, 2026.",
    },
)


def get_available_models() -> list[AvailableModel]:
    """Supported models only. Callers receive fresh copies and cannot mutate the catalog."""
    return [AvailableModel.model_validate(model) for model in _KNOWN_MODELS if model["compatibility"] == "supported"]


def get_available_model(model_id: str) -> AvailableModel | None:
    for model in _KNOWN_MODELS:
        if model["id"] == model_id and model["compatibility"] == "supported":
            return AvailableModel.model_validate(model)
    return None


def get_known_models() -> list[AvailableModel]:
    return [AvailableModel.model_validate(model) for model in _KNOWN_MODELS]


def get_known_model(model_id: str) -> AvailableModel | None:
    for model in _KNOWN_MODELS:
        if model["id"] == model_id:
            return AvailableModel.model_validate(model)
    return None
