"""Unit tests for the prediction wrapper."""

from __future__ import annotations

from pathlib import Path

from app.model import TriageModel


def test_prediction_is_ranked_and_normalised(trained_model: dict[str, Path]) -> None:
    model = TriageModel.load(trained_model["model"], trained_model["metrics"])

    prediction = model.classify("where is my parcel", 0.45)

    assert prediction.category == "shipping"
    assert 0.0 <= prediction.confidence <= 1.0
    assert len(prediction.alternatives) == 2
    assert prediction.alternatives[0].confidence <= prediction.confidence
    assert prediction.alternatives[0].confidence >= prediction.alternatives[1].confidence


def test_threshold_decides_the_human_review_flag(trained_model: dict[str, Path]) -> None:
    model = TriageModel.load(trained_model["model"], trained_model["metrics"])

    assert model.classify("where is my parcel", 0.0).needs_human_review is False
    assert model.classify("where is my parcel", 1.0).needs_human_review is True


def test_model_exposes_its_categories_and_version(trained_model: dict[str, Path]) -> None:
    model = TriageModel.load(trained_model["model"], trained_model["metrics"])

    assert len(model.categories) == 5
    assert model.version == "1.0.0"
