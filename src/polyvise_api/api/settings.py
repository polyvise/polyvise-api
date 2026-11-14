"""Service-level settings, read from the environment once at startup."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from ..core.config import is_production


@dataclass(frozen=True)
class ApiSettings:
    #: Accepted API keys (`Authorization: Bearer <key>` or `X-API-Key`). Empty disables auth.
    api_keys: frozenset[str] = field(default_factory=frozenset)
    production: bool = False
    #: Hostnames a run may name as a callback LLM provider. Empty disables callbacks.
    callback_hosts: frozenset[str] = field(default_factory=frozenset)
    #: How long a finished background job (and its checkpoint) stays resumable.
    job_ttl_seconds: float = 3600.0
    #: SSE keep-alive comment interval.
    heartbeat_seconds: float = 15.0
    #: Every lab model is a paid call, so the fan-out stays deliberately small.
    lab_max_models: int = 3

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ApiSettings:
        env = os.environ if env is None else env
        production = is_production(env)
        keys = frozenset(item.strip() for item in env.get("POLYVISE_API_KEYS", "").split(",") if item.strip())
        if production and not keys and env.get("POLYVISE_API_ALLOW_ANONYMOUS") != "true":
            raise RuntimeError(
                "POLYVISE_API_KEYS must be set in production (or set POLYVISE_API_ALLOW_ANONYMOUS=true behind a private network)."
            )
        hosts = frozenset(
            item.strip().lower() for item in env.get("POLYVISE_API_CALLBACK_HOSTS", "").split(",") if item.strip()
        )
        return cls(
            api_keys=keys,
            production=production,
            callback_hosts=hosts,
            job_ttl_seconds=float(env.get("POLYVISE_API_JOB_TTL_SECONDS", "3600")),
            heartbeat_seconds=float(env.get("POLYVISE_API_HEARTBEAT_SECONDS", "15")),
            lab_max_models=int(env.get("POLYVISE_API_LAB_MAX_MODELS", "3")),
        )
