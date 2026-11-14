"""Service-level settings, read from the environment once at startup."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from ..core.config import is_production

PER_CLIENT_KEY_PREFIX = "POLYVISE_API_KEY_"
MIN_PRODUCTION_KEY_LENGTH = 32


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
        """Keys come from `POLYVISE_API_KEYS` (comma-separated) and from any
        `POLYVISE_API_KEY_<CLIENT>` variable, so each client's key can live in
        its own secret and be rotated or revoked independently."""
        env = os.environ if env is None else env
        production = is_production(env)
        keys = {item.strip() for item in env.get("POLYVISE_API_KEYS", "").split(",") if item.strip()}
        keys |= {
            value.strip() for name, value in env.items() if name.startswith(PER_CLIENT_KEY_PREFIX) and value.strip()
        }
        if production and not keys and env.get("POLYVISE_API_ALLOW_ANONYMOUS") != "true":
            raise RuntimeError(
                "Set POLYVISE_API_KEY_<CLIENT> or POLYVISE_API_KEYS in production "
                "(or POLYVISE_API_ALLOW_ANONYMOUS=true behind a private network)."
            )
        if production and any(len(key) < MIN_PRODUCTION_KEY_LENGTH for key in keys):
            raise RuntimeError(
                f"API keys must be at least {MIN_PRODUCTION_KEY_LENGTH} characters in production (use `openssl rand -hex 32`)."
            )
        hosts = frozenset(
            item.strip().lower() for item in env.get("POLYVISE_API_CALLBACK_HOSTS", "").split(",") if item.strip()
        )
        return cls(
            api_keys=frozenset(keys),
            production=production,
            callback_hosts=hosts,
            job_ttl_seconds=float(env.get("POLYVISE_API_JOB_TTL_SECONDS", "3600")),
            heartbeat_seconds=float(env.get("POLYVISE_API_HEARTBEAT_SECONDS", "15")),
            lab_max_models=int(env.get("POLYVISE_API_LAB_MAX_MODELS", "3")),
        )
