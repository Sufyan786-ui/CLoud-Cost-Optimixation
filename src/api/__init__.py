"""API package providing FastAPI REST services for forecast, optimization, replay, and what-if simulation."""

from src.api.app import app, create_app

__all__ = ["app", "create_app"]
