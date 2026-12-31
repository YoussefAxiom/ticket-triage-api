"""Support Ticket Triage API.

A small, honest ML service: one trained text classifier behind a typed HTTP
interface, with a confidence threshold that sends uncertain tickets to a human
instead of guessing.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .model import Prediction, TriageModel
from .schemas import (
    AlternativeOut,
    BatchRequest,
    BatchResponse,
    BatchResult,
    ClassifyRequest,
    HealthResponse,
    ModelInfo,
    PredictionOut,
)

logger = logging.getLogger("triage")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    try:
        app.state.model = TriageModel.load(settings.model_path, settings.metrics_path)
        logger.info("loaded triage model %s from %s", app.state.model.version, settings.model_path)
    except FileNotFoundError:
        app.state.model = None
        logger.error("no model at %s - run `make train`", settings.model_path)
    yield


app = FastAPI(
    title="Support Ticket Triage API",
    version="1.0.0",
    summary="Route customer support tickets to the right team, and escalate the uncertain ones.",
    lifespan=lifespan,
)

# The API is read-only classification with no user data, so a permissive default is
# deliberate for the public demo; set TRIAGE_ALLOWED_ORIGINS to lock it to your own pages.
_allowed_origins = [origin.strip() for origin in os.getenv("TRIAGE_ALLOWED_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def get_model(request: Request) -> TriageModel:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Run `make train` and restart the service.")
    return model


def to_schema(prediction: Prediction) -> PredictionOut:
    return PredictionOut(
        category=prediction.category,
        confidence=prediction.confidence,
        alternatives=[AlternativeOut(category=a.category, confidence=a.confidence) for a in prediction.alternatives],
        needs_human_review=prediction.needs_human_review,
    )


@app.get("/live", tags=["ops"])
def live() -> dict[str, str]:
    """Liveness: the process is up and serving HTTP. It says nothing about the model."""
    return {"status": "alive"}


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(request: Request, response: Response) -> HealthResponse:
    """Readiness: can this instance actually route a ticket right now?"""
    model: TriageModel | None = getattr(request.app.state, "model", None)
    if model is None:
        # 503, not 200 with status="degraded". A container check, a load balancer and
        # Render's healthCheckPath only read the status code, so a service that cannot
        # classify anything has to say so in the code - otherwise the deploy is declared
        # healthy and every /classify call answers 503 while traffic keeps arriving.
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if model is not None else "degraded",
        model_loaded=model is not None,
        model_version=model.version if model is not None else None,
    )


@app.get("/model", response_model=ModelInfo, tags=["ops"])
def model_info(model: TriageModel = Depends(get_model)) -> ModelInfo:
    settings = get_settings()
    return ModelInfo(
        version=model.version,
        categories=model.categories,
        trained_at=model.metadata.get("trained_at"),
        samples=model.metadata.get("samples"),
        confidence_threshold=settings.confidence_threshold,
        metrics=model.metrics,
    )


@app.post("/classify", response_model=PredictionOut, tags=["triage"])
def classify(payload: ClassifyRequest, model: TriageModel = Depends(get_model)) -> PredictionOut:
    threshold = payload.threshold if payload.threshold is not None else get_settings().confidence_threshold
    return to_schema(model.classify(payload.text, threshold))


@app.post("/classify/batch", response_model=BatchResponse, tags=["triage"])
def classify_batch(payload: BatchRequest, model: TriageModel = Depends(get_model)) -> BatchResponse:
    threshold = get_settings().confidence_threshold
    results = [
        BatchResult(id=item.id, prediction=to_schema(model.classify(item.text, threshold)))
        for item in payload.items
    ]
    return BatchResponse(
        results=results,
        needs_human_review=sum(1 for result in results if result.prediction.needs_human_review),
    )
