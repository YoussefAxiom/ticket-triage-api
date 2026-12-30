"""Shared fixtures.

The suite trains a real model once per session into a temporary directory and
points the API at it, so tests exercise the same code path as production
instead of a mocked predictor.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterator

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def trained_model(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    from training.train import train

    output_dir = tmp_path_factory.mktemp("triage-model")
    model_path = output_dir / "triage.joblib"
    metrics_path = output_dir / "metrics.json"

    train(ROOT / "data" / "tickets.csv", model_path, metrics_path)

    os.environ["TRIAGE_MODEL_PATH"] = str(model_path)
    os.environ["TRIAGE_METRICS_PATH"] = str(metrics_path)

    return {"model": model_path, "metrics": metrics_path}


@pytest.fixture(scope="session")
def client(trained_model: dict[str, Path]) -> Iterator["object"]:
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client
