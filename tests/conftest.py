from __future__ import annotations

import os

import pytest

_ENV_PREFIXES = ("POLYVISE_", "OPENROUTER_", "BRAVE_", "TAVILY_", "ANTHROPIC_", "GOOGLE_GENERATIVE", "OPENAI_API")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts from the library defaults, like `loadDebateRuntimeConfig({})`."""
    for key in list(os.environ):
        if key.startswith(_ENV_PREFIXES) or key == "NODE_ENV":
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
