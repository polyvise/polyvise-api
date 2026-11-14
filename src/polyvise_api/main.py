"""ASGI entry point: `uvicorn polyvise_api.main:app`."""

from .api import create_app

app = create_app()
