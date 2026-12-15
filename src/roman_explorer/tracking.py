"""Thin MLflow wrapper: local file store under ./mlruns, one experiment per model family.

mlflow-skinny keeps the dependency footprint small but has no SQL store, so the file store is
used explicitly (MLflow marks it maintenance-only; fine for a single-user project).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import mlflow

from roman_explorer.config import REPO_ROOT


def setup(experiment: str) -> None:
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri((REPO_ROOT / "mlruns").as_uri())
    mlflow.set_experiment(experiment)


def file_hash(*paths: Path) -> str:
    """Short content hash identifying a dataset/benchmark version."""
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()[:12]
