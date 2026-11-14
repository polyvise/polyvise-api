"""Portable daily publish manifests (`src/publishing/manifest.ts`)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import Field, field_validator

from .base import CamelModel, Opt

PublishProvider = Literal["google_cloud", "cloudflare", "hostinger", "other"]
PublishArtifactKind = Literal[
    "manifest", "full_state", "summary", "debates", "sources", "claims", "scorecards", "report"
]

_ISO_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")


class PublishArtifact(CamelModel):
    kind: PublishArtifactKind
    path: Annotated[str, Field(min_length=1)]
    content_type: Annotated[str, Field(min_length=1)]
    bytes: Annotated[int, Field(ge=0)] | None = Opt()
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = Opt()


class DailyPublishManifest(CamelModel):
    schema_version: Literal[1]
    run_date: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    generated_at: str
    provider: PublishProvider
    environment: Literal["local", "staging", "production"]
    status: Literal["complete", "partial", "failed"]
    current_pointer: Annotated[str, Field(min_length=1)]
    artifacts: Annotated[list[PublishArtifact], Field(min_length=1)]
    notes: list[str] = Field(default_factory=list)

    @field_validator("generated_at")
    @classmethod
    def _datetime(cls, value: str) -> str:
        # zod's `.datetime()` accepts UTC ISO strings with a trailing Z only.
        if not _ISO_DATETIME.match(value):
            raise ValueError("Invalid ISO datetime")
        return value


def create_daily_publish_manifest(
    *,
    run_date: str,
    provider: PublishProvider,
    artifacts: list[PublishArtifact] | list[dict],
    generated_at: str | None = None,
    environment: str | None = None,
    status: str | None = None,
    base_path: str | None = None,
    notes: list[str] | None = None,
) -> DailyPublishManifest:
    base = base_path or f"daily/{run_date}"
    return DailyPublishManifest.model_validate(
        {
            "schemaVersion": 1,
            "runDate": run_date,
            "generatedAt": generated_at or datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "provider": provider,
            "environment": environment or "local",
            "status": status or "complete",
            "currentPointer": f"{base}/manifest.json",
            "artifacts": [a.dump() if isinstance(a, PublishArtifact) else a for a in artifacts],
            "notes": notes or [],
        }
    )


def default_daily_artifacts(run_date: str) -> list[PublishArtifact]:
    base = f"daily/{run_date}"
    return [
        PublishArtifact(kind="manifest", path=f"{base}/manifest.json", content_type="application/json"),
        PublishArtifact(kind="full_state", path=f"{base}/full-state.json", content_type="application/json"),
        PublishArtifact(kind="summary", path=f"{base}/summary.json", content_type="application/json"),
        PublishArtifact(kind="report", path=f"{base}/report.md", content_type="text/markdown"),
    ]
