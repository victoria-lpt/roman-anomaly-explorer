"""Artefact classifier: a small MLP on frozen encoder (or PCA) features.

Classes: clean, cosmic_ray, trail, hot_column, spike. Injected artefacts come from training-
region cutouts; spikes are real diffraction-spike fragments from the training region.
Astrophysical anomalies in the benchmark are expected to be classified as ``clean``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

from roman_explorer.data.dataset import SPIKE_DIST, CutoutStore
from roman_explorer.synth import inject

CLASSES = ("clean", "cosmic_ray", "trail", "hot_column", "spike")
INJECTORS = {
    "cosmic_ray": inject.cosmic_ray,
    "trail": inject.trail,
    "hot_column": inject.hot_column,
}
BENCH_TO_CLASS = {
    "normal": "clean",
    "merger": "clean",
    "point_on_galaxy": "clean",
    "arc": "clean",
    "cosmic_ray": "cosmic_ray",
    "trail": "trail",
    "hot_column": "hot_column",
    "spike": "spike",
}


def build_training_set(
    store: CutoutStore, split: pd.Series, n_per_class: int = 5000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = store.index[(split == "train").to_numpy()]
    clean = idx[idx["kind"].isin(["galaxy", "star"]) & (idx["bright_dist"] >= SPIKE_DIST)]
    spikes = idx[idx["kind"] == "spike"]

    def pick(pool: pd.DataFrame, n: int) -> np.ndarray:
        return pool["gid"].to_numpy()[rng.choice(len(pool), n, replace=len(pool) < n)]

    xs, ys = [store.stamps(pick(clean, n_per_class))], [np.zeros(n_per_class, int)]
    for name, fn in INJECTORS.items():
        base = store.stamps(pick(clean, n_per_class))
        amps = inject.log_uniform(rng, 3.0, 100.0, n_per_class)
        xs.append(np.stack([fn(base[i], rng, float(amps[i])) for i in range(n_per_class)]))
        ys.append(np.full(n_per_class, CLASSES.index(name)))
    n_spike = min(n_per_class, len(spikes))
    xs.append(store.stamps(pick(spikes, n_spike)))
    ys.append(np.full(n_spike, CLASSES.index("spike")))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


class ArtefactHead(nn.Module):
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, dim_in: int, n_classes: int = len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, n_classes),
        )
        self.register_buffer("mean", torch.zeros(dim_in))
        self.register_buffer("std", torch.ones(dim_in))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.net((f - self.mean) / self.std)


def train_head(feats: np.ndarray, y: np.ndarray, epochs: int = 40, seed: int = 0) -> ArtefactHead:
    torch.manual_seed(seed)
    f = torch.as_tensor(feats, dtype=torch.float32)
    t = torch.as_tensor(y)
    head = ArtefactHead(f.shape[1])
    head.mean.copy_(f.mean(0))
    head.std.copy_(f.std(0).clamp(min=1e-6))
    counts = torch.bincount(t, minlength=len(CLASSES)).float()
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (len(CLASSES) * counts.clamp(min=1)))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        head.train()
        for b in torch.randperm(len(f), generator=gen).split(512):
            opt.zero_grad()
            loss_fn(head(f[b]), t[b]).backward()
            opt.step()
    head.eval()
    return head


@torch.no_grad()
def predict_proba(head: ArtefactHead, feats: np.ndarray) -> np.ndarray:
    return torch.softmax(head(torch.as_tensor(feats, dtype=torch.float32)), 1).numpy()


def evaluate_head(
    head: ArtefactHead,
    featurize: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    meta: pd.DataFrame,
) -> dict:
    proba = predict_proba(head, featurize(x))
    pred = proba.argmax(1)
    true = meta["label"].map(BENCH_TO_CLASS).map(CLASSES.index).to_numpy()
    report = classification_report(
        true,
        pred,
        labels=range(len(CLASSES)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    anomalies = meta["group"].to_numpy() == "anomaly"
    return {
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {c: report[c] for c in CLASSES},
        "anomalies_flagged_as_artefact": float((pred[anomalies] != 0).mean()),
        "confusion": confusion_matrix(true, pred, labels=range(len(CLASSES))).tolist(),
    }
