"""Anomaly-ranking metrics against an injection benchmark.

Convention: higher score = more anomalous. Each positive label is scored against the
``normal`` set only, so per-type numbers are not affected by the other injected types.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

FPR = 0.01  # operating point: flag the top 1% of normal cutouts


def threshold_at_fpr(normal_scores: np.ndarray, fpr: float = FPR) -> float:
    return float(np.quantile(normal_scores, 1.0 - fpr))


def per_type_metrics(scores: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    normal = scores[meta["label"].to_numpy() == "normal"]
    thr = threshold_at_fpr(normal)
    rows = []
    for label in [lb for lb in meta["label"].unique() if lb != "normal"]:
        pos = scores[meta["label"].to_numpy() == label]
        y = np.r_[np.zeros(len(normal)), np.ones(len(pos))]
        s = np.r_[normal, pos]
        rows.append(
            {
                "label": label,
                "group": meta.loc[meta["label"] == label, "group"].iloc[0],
                "n": len(pos),
                "auroc": roc_auc_score(y, s),
                "auprc": average_precision_score(y, s),
                "recall_at_1pct_fpr": float((pos > thr).mean()),
            }
        )
    return pd.DataFrame(rows).set_index("label")


def summary_metrics(scores: np.ndarray, meta: pd.DataFrame, ks=(50, 100, 200)) -> dict:
    """Headline numbers over normals + all astrophysical anomalies (artefacts excluded)."""
    keep = meta["group"].isin(["normal", "anomaly"]).to_numpy()
    s, y = scores[keep], (meta.loc[keep, "group"] == "anomaly").to_numpy().astype(int)
    order = np.argsort(-s)
    out = {
        "anomaly_auroc": float(roc_auc_score(y, s)),
        "anomaly_auprc": float(average_precision_score(y, s)),
        "anomaly_prevalence": float(y.mean()),
    }
    for k in ks:
        out[f"anomaly_precision_at_{k}"] = float(y[order[:k]].mean())
    return out


def recovery_curve(
    scores: np.ndarray, meta: pd.DataFrame, label: str, bins: np.ndarray
) -> pd.DataFrame:
    """Fraction of injected ``label`` objects above the 1%-FPR threshold, per strength bin."""
    thr = threshold_at_fpr(scores[meta["label"].to_numpy() == "normal"])
    m = meta["label"].to_numpy() == label
    strength, hit = meta.loc[m, "strength"].to_numpy(), scores[m] > thr
    which = np.digitize(strength, bins) - 1
    which[strength == bins[-1]] = len(bins) - 2  # last bin is closed on the right
    rows = []
    for b in range(len(bins) - 1):
        sel = which == b
        rows.append(
            {
                "lo": bins[b],
                "hi": bins[b + 1],
                "n": int(sel.sum()),
                "recovered": float(hit[sel].mean()) if sel.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)
