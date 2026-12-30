"""Prediction wrapper around the trained scikit-learn pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib


@dataclass(frozen=True)
class Alternative:
    category: str
    confidence: float


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float
    alternatives: list[Alternative]
    needs_human_review: bool


class TriageModel:
    """Loads one joblib payload and turns a raw ticket into a routing decision.

    The confidence threshold is the product rule: below it the ticket is routed
    to a human queue instead of the team inbox, because a wrong auto-route is
    more expensive than a manual read.
    """

    def __init__(self, pipeline: Any, metadata: dict[str, Any] | None = None, metrics: dict[str, Any] | None = None):
        self._pipeline = pipeline
        self.metadata = metadata or {}
        self.metrics = metrics or {}

    @classmethod
    def load(cls, model_path: Path | str, metrics_path: Path | str | None = None) -> "TriageModel":
        payload = joblib.load(Path(model_path))
        metrics: dict[str, Any] = {}
        if metrics_path is not None and Path(metrics_path).exists():
            metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
        return cls(payload["pipeline"], payload.get("metadata", {}), metrics)

    @property
    def categories(self) -> list[str]:
        return [str(label) for label in self._pipeline.classes_]

    @property
    def version(self) -> str:
        return str(self.metadata.get("version", "unknown"))

    def classify(self, text: str, threshold: float) -> Prediction:
        cleaned = " ".join(text.split())
        probabilities = self._pipeline.predict_proba([cleaned])[0]
        ranked = sorted(
            zip(self._pipeline.classes_, (float(score) for score in probabilities)),
            key=lambda item: item[1],
            reverse=True,
        )

        label, score = ranked[0]
        alternatives = [Alternative(str(name), round(value, 4)) for name, value in ranked[1:3]]

        return Prediction(
            category=str(label),
            confidence=round(score, 4),
            alternatives=alternatives,
            needs_human_review=score < threshold,
        )
