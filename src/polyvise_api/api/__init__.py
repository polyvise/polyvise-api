"""HTTP layer: FastAPI app, provider composition, and run orchestration."""

from .app import create_app

__all__ = ["create_app"]
