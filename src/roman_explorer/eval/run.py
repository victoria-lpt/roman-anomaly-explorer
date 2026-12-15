"""Shared evaluation: score a benchmark, compute metrics, log to MLflow, write artefacts."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from roman_explorer.eval.benchmark import load_benchmark
from roman_explorer.eval.metrics import per_type_metrics, recovery_curve, summary_metrics

STRENGTH_BINS = np.geomspace(2.0, 100.0, 9)


def evaluate(
    score_fn: Callable[[np.ndarray], np.ndarray],
    bench_dir: Path,
    which: str,
    out_dir: Path,
) -> dict:
    x, meta = load_benchmark(bench_dir, which)
    scores = score_fn(x)
    per_type = per_type_metrics(scores, meta)
    summary = summary_metrics(scores, meta)
    curves = pd.concat(
        [
            recovery_curve(scores, meta, lb, STRENGTH_BINS).assign(label=lb)
            for lb in meta.loc[meta["strength"].notna(), "label"].unique()
        ],
        ignore_index=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    per_type.to_csv(out_dir / f"{which}_per_type.csv")
    curves.to_csv(out_dir / f"{which}_recovery.csv", index=False)
    meta.assign(score=scores).to_parquet(out_dir / f"{which}_scores.parquet", index=False)
    (out_dir / f"{which}_summary.json").write_text(json.dumps(summary, indent=2))

    if mlflow.active_run():
        mlflow.log_metrics({f"{which}/{k}": v for k, v in summary.items()})
        for label, row in per_type.iterrows():
            mlflow.log_metrics(
                {
                    f"{which}/{label}/auroc": row["auroc"],
                    f"{which}/{label}/recall_at_1pct_fpr": row["recall_at_1pct_fpr"],
                }
            )
        mlflow.log_artifacts(str(out_dir))
    return {"summary": summary, "per_type": per_type}
