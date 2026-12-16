"""Evaluate an encoder on the injection benchmark: kNN anomaly score in embedding space."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from roman_explorer.data.dataset import SPIKE_DIST, CutoutStore
from roman_explorer.eval.knn import KNNScorer
from roman_explorer.eval.run import evaluate
from roman_explorer.models.encoder import Encoder
from roman_explorer.train.ssl import embed


def train_gids(store: CutoutStore, split: pd.Series, n: int, seed: int) -> np.ndarray:
    gids = store.index.loc[(split == "train").to_numpy(), "gid"].to_numpy()
    rng = np.random.default_rng(seed)
    return gids[rng.choice(len(gids), min(n, len(gids)), replace=False)]


def monitor_set(store: CutoutStore, split: pd.Series, seed: int = 0) -> dict[str, np.ndarray]:
    """Clean stars/galaxies from train (5k) and val (2k) for the kNN accuracy monitor."""
    rng = np.random.default_rng(seed)
    out = {}
    for which, n in (("train", 5000), ("val", 2000)):
        idx = store.index[(split == which).to_numpy()]
        idx = idx[idx["kind"].isin(["galaxy", "star"]) & (idx["bright_dist"] >= SPIKE_DIST)]
        pick = idx.iloc[rng.choice(len(idx), min(n, len(idx)), replace=False)]
        out[f"{which}_x"] = store.stamps(pick["gid"].to_numpy())
        out[f"{which}_y"] = (pick["kind"] == "star").to_numpy().astype(int)
    return out


def evaluate_encoder(
    encoder: Encoder,
    store: CutoutStore,
    split: pd.Series,
    bench_dir: Path,
    out_dir: Path,
    n_bank: int = 50000,
    k: int = 10,
    seed: int = 0,
) -> dict[str, dict]:
    bank = embed(encoder, store.stamps(train_gids(store, split, n_bank, seed)))
    knn = KNNScorer(k=k, metric="cosine").fit(bank)

    def score(x: np.ndarray) -> np.ndarray:
        return knn.score(embed(encoder, x))

    return {which: evaluate(score, bench_dir, which, out_dir) for which in ("val", "test")}
