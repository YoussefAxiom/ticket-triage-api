"""Request and response models for the triage API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


def _clean_text(value: str) -> str:
    """Collapse whitespace and reject input that is only whitespace."""
    cleaned = " ".join(value.split())
    if len(cleaned) < 3:
        raise ValueError("text must contain at least 3 visible characters")
    return cleaned


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=3, max_length=2000, description="The customer message to route.")
    threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Override the server-side confidence threshold for this request.",
    )

    _normalise_text = field_validator("text")(_clean_text)


class AlternativeOut(BaseModel):
    category: str
    confidence: float


class PredictionOut(BaseModel):
    category: str
    confidence: float
    alternatives: list[AlternativeOut]
    needs_human_review: bool


class BatchItem(BaseModel):
    id: str | None = Field(default=None, max_length=100, description="Your own identifier for this ticket.")
    text: str = Field(min_length=3, max_length=2000)

    _normalise_text = field_validator("text")(_clean_text)


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(min_length=1, max_length=100)


class BatchResult(BaseModel):
    id: str | None
    prediction: PredictionOut


class BatchResponse(BaseModel):
    results: list[BatchResult]
    needs_human_review: int


class ModelInfo(BaseModel):
    version: str
    categories: list[str]
    trained_at: str | None
    samples: int | None
    confidence_threshold: float
    metrics: dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
