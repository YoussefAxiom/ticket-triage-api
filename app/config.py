"""Runtime settings, resolved from the environment on every call.

Reading the environment at call time (instead of import time) keeps the test
suite able to point the API at a freshly trained throwaway model.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model_path: Path
    metrics_path: Path
    confidence_threshold: float
    version: str


def get_settings() -> Settings:
    return Settings(
        model_path=Path(os.getenv("TRIAGE_MODEL_PATH", str(BASE_DIR / "models" / "triage.joblib"))),
        metrics_path=Path(os.getenv("TRIAGE_METRICS_PATH", str(BASE_DIR / "models" / "metrics.json"))),
        confidence_threshold=float(os.getenv("TRIAGE_CONFIDENCE_THRESHOLD", "0.45")),
        version="1.0.0",
    )
