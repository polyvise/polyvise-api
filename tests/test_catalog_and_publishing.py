"""Ports of polyvise-core `tests/models.test.ts` and `tests/publishing.test.ts`."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from polyvise_api.core.catalog import get_available_model, get_available_models, get_known_model, get_known_models
from polyvise_api.core.publishing import DailyPublishManifest, create_daily_publish_manifest, default_daily_artifacts


class TestModelCatalog:
    def test_returns_unique_openrouter_ids_with_normalized_metadata(self):
        models = get_available_models()
        assert len(models) > 10
        assert len({m.id for m in models}) == len(models)
        assert all("/" in m.id for m in models)
        assert all(m.label and m.provider and m.tier for m in models)
        assert all(m.compatibility == "supported" for m in models)

    def test_returns_defensive_copies(self):
        models = get_available_models()
        models[0].label = "changed"
        assert get_available_models()[0].label != "changed"

    def test_keeps_incompatible_models_known_but_unavailable(self):
        assert get_available_model("openai/gpt-5.5").label == "GPT-5.5"
        assert get_available_model("moonshotai/kimi-k3") is None
        assert get_known_model("moonshotai/kimi-k3").compatibility == "experimental"
        assert len(get_known_models()) == 15
        assert get_available_model("unknown/model") is None


class TestDailyPublishManifest:
    def test_creates_a_portable_manifest_for_local_batch_uploads(self):
        manifest = create_daily_publish_manifest(
            run_date="2026-05-15",
            generated_at="2026-05-15T08:00:00.000Z",
            provider="cloudflare",
            environment="staging",
            artifacts=default_daily_artifacts("2026-05-15"),
        )
        assert manifest.current_pointer == "daily/2026-05-15/manifest.json"
        assert [a.kind for a in manifest.artifacts] == ["manifest", "full_state", "summary", "report"]
        assert DailyPublishManifest.model_validate(manifest.dump()) == manifest

    def test_rejects_invalid_run_dates_and_checksums(self):
        with pytest.raises(ValidationError):
            create_daily_publish_manifest(
                run_date="05/15/2026", provider="google_cloud", artifacts=default_daily_artifacts("2026-05-15")
            )
        with pytest.raises(ValidationError):
            DailyPublishManifest.model_validate(
                {
                    "schemaVersion": 1,
                    "runDate": "2026-05-15",
                    "generatedAt": "2026-05-15T08:00:00.000Z",
                    "provider": "google_cloud",
                    "environment": "production",
                    "status": "complete",
                    "currentPointer": "daily/2026-05-15/manifest.json",
                    "artifacts": [
                        {
                            "kind": "summary",
                            "path": "daily/2026-05-15/summary.json",
                            "contentType": "application/json",
                            "sha256": "not-a-checksum",
                        }
                    ],
                }
            )
