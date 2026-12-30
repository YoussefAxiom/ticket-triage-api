"""Train the ticket triage classifier.

The pipeline is deliberately small: TF-IDF over words and character n-grams,
then multinomial logistic regression. That combination is fast, explainable,
handles short texts with typos well, and gives calibrated-ish probabilities we
can threshold on.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA = BASE_DIR / "data" / "tickets.csv"
DEFAULT_MODEL = BASE_DIR / "models" / "triage.joblib"
DEFAULT_METRICS = BASE_DIR / "models" / "metrics.json"

MODEL_VERSION = "1.0.0"
RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )
    classifier = LogisticRegression(
        max_iter=2000,
        C=4.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def load_dataset(data_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(data_path)
    missing = {"text", "category"} - set(frame.columns)
    if missing:
        raise ValueError(f"{data_path} is missing required columns: {sorted(missing)}")

    frame = frame.dropna(subset=["text", "category"]).copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["category"] = frame["category"].astype(str).str.strip()
    frame = frame[frame["text"].str.len() >= 3]

    if frame["category"].nunique() < 2:
        raise ValueError("need at least two categories to train a classifier")
    return frame


def analyse_thresholds(texts: list[str], labels: list[str]) -> list[dict[str, float]]:
    """How the confidence threshold trades coverage for accuracy.

    Out-of-fold probabilities on the whole dataset: for each threshold we report
    the share of tickets auto-routed and how accurate those routes were. This is
    the evidence behind the default threshold in app/config.py.
    """
    probabilities = cross_val_predict(
        build_pipeline(),
        texts,
        labels,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        method="predict_proba",
    )
    classes = sorted(set(labels))
    predicted = [classes[index] for index in probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)

    table: list[dict[str, float]] = []
    for threshold in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        routed = confidence >= threshold
        if not routed.any():
            continue
        correct = sum(1 for p, t, keep in zip(predicted, labels, routed) if keep and p == t)
        table.append(
            {
                "threshold": threshold,
                "coverage": round(float(routed.mean()), 3),
                "accuracy_on_routed": round(correct / int(routed.sum()), 3),
                "routed": int(routed.sum()),
            }
        )
    return table


def train(
    data_path: Path = DEFAULT_DATA,
    model_path: Path = DEFAULT_MODEL,
    metrics_path: Path = DEFAULT_METRICS,
    test_size: float = 0.2,
) -> dict[str, Any]:
    frame = load_dataset(data_path)
    texts = frame["text"].tolist()
    labels = frame["category"].tolist()

    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, stratify=labels, random_state=RANDOM_STATE
    )

    pipeline = build_pipeline().fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    per_class = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    cv_scores = cross_val_score(
        build_pipeline(),
        texts,
        labels,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1_macro",
    )

    threshold_table = analyse_thresholds(texts, labels)

    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "macro_f1": round(float(f1_score(y_test, predictions, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_test, predictions, average="weighted")), 4),
        "cv_macro_f1_mean": round(float(cv_scores.mean()), 4),
        "cv_macro_f1_std": round(float(cv_scores.std()), 4),
        "threshold_analysis": threshold_table,
        "per_class": {
            label: {metric: round(float(value), 4) for metric, value in scores.items()}
            for label, scores in per_class.items()
            if isinstance(scores, dict) and label not in {"accuracy", "macro avg", "weighted avg"}
        },
        "n_samples": len(texts),
        "n_train": len(x_train),
        "n_test": len(x_test),
        "test_size": test_size,
        "random_state": RANDOM_STATE,
        "categories": sorted(set(labels)),
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "pipeline": pipeline,
            "metadata": {
                "version": MODEL_VERSION,
                "trained_at": trained_at,
                "samples": len(texts),
                "categories": metrics["categories"],
            },
        },
        model_path,
    )
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the support ticket triage classifier.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    metrics = train(args.data, args.model, args.metrics, args.test_size)
    summary = {key: metrics[key] for key in ("accuracy", "macro_f1", "cv_macro_f1_mean", "n_train", "n_test")}
    print(json.dumps(summary, indent=2))
    print(f"model   -> {args.model}")
    print(f"metrics -> {args.metrics}")


if __name__ == "__main__":
    main()
