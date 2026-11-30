"""
Module: app
Purpose: FastAPI application initialization, CORS configuration, and middleware setup.
"""

from __future__ import annotations

from pathlib import Path
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.api.routes import router


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    application = FastAPI(
        title="Uncertainty-Aware Cloud Cost Optimization API",
        version="1.0.0",
        description=(
            "Probabilistic demand forecasting, Newsvendor commitment sizing, "
            "Spot interruption risk gating, fleet rightsizing, and multi-cloud FinOps API."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(router)
    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.app:app", host="127.0.0.1", port=8000, reload=True)
