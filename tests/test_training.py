"""Dataset and training-quality tests.

These are the release gates: if the data drifts or a dependency upgrade quietly
degrades the model, the build fails instead of shipping a worse router.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_dataset_is_complete_and_balanced() -> None:
    frame = pd.read_csv(ROOT / "data" / "tickets.csv")

    assert set(frame.columns) == {"text", "category"}
    assert len(frame) >= 100
    assert frame["text"].is_unique
    assert frame["category"].nunique() == 5
    assert frame["category"].value_counts().min() >= 20
    assert (frame["text"].str.len() >= 3).all()


def test_holdout_quality_meets_the_release_bar(trained_model: dict[str, Path]) -> None:
    metrics = json.loads(trained_model["metrics"].read_text(encoding="utf-8"))

    assert metrics["accuracy"] >= 0.75
    assert metrics["macro_f1"] >= 0.70
    assert metrics["cv_macro_f1_mean"] >= 0.70
    assert metrics["n_test"] >= 20


def test_threshold_analysis_shows_a_useful_trade_off(trained_model: dict[str, Path]) -> None:
    metrics = json.loads(trained_model["metrics"].read_text(encoding="utf-8"))
    table = metrics["threshold_analysis"]

    coverages = [row["coverage"] for row in table]
    assert coverages == sorted(coverages, reverse=True), "higher thresholds must route fewer tickets"

    assert any(row["accuracy_on_routed"] >= 0.9 for row in table), "no threshold reaches 90% routing accuracy"
    assert table[-1]["coverage"] < table[0]["coverage"]
