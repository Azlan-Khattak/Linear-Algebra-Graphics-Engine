"""FastAPI application entrypoint for the 2D/3D Linear Algebra Graphics Engine."""

from __future__ import annotations

import os
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .routes import router

app = FastAPI(
    title="2D/3D Linear Algebra Graphics & Transformation Engine API",
    description=(
        "REST API powered strictly by from-scratch Chapters 1 & 2 algorithms from "
        "David C. Lay's *Linear Algebra and Its Applications (5th Ed.)* — zero "
        "numpy.linalg or scipy.linalg calls."
    ),
    version="2.1.0",
)

_DEFAULT_CORS_ORIGINS = (
    "https://la-graphics-engine.vercel.app,"
    "http://localhost:5173,"
    "http://127.0.0.1:5173,"
    "http://localhost:4173,"
    "http://127.0.0.1:4173,"
    "http://localhost:3000"
)
_raw_origins = os.getenv("CORS_ORIGINS") or _DEFAULT_CORS_ORIGINS
_origins = [o.strip().rstrip("/") for o in _raw_origins.split(",") if o.strip().rstrip("/")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Process-Time-Ms"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Attach X-Process-Time-Ms timing header to every API response."""
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


app.include_router(router)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Lightweight liveness check for local dev, Docker, and cloud deployments."""
    return {"status": "ok", "engine": "lay-ch1-2-from-scratch"}
