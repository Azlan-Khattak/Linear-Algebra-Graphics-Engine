"""FastAPI application entrypoint for the 2D/3D Linear Algebra Graphics Engine."""

from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes import router

app = FastAPI(
    title="2D/3D Linear Algebra Graphics & Transformation Engine API",
    description=(
        "REST API powered strictly by from-scratch Chapters 1 & 2 algorithms from "
        "David C. Lay's *Linear Algebra and Its Applications (5th Ed.)* — zero "
        "numpy.linalg or scipy.linalg calls."
    ),
    version="2.0.0",
)

_raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173,http://localhost:3000",
)
_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Lightweight liveness check for local dev, Docker, and cloud deployments."""
    return {"status": "ok", "engine": "lay-ch1-2-from-scratch"}
