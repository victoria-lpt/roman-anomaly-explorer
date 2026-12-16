"""Build the scored catalog the web app serves.

For every cutout: kNN anomaly score (vs a training-region bank, excluding the object itself),
its percentile, artefact-class probabilities, and an L2-normalised embedding for similarity
search. A subset (random sample plus the top anomalies) gets 2D UMAP coordinates for the map.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from roman_explorer.data.dataset import CutoutStore
from roman_explorer.eval.encoder_eval import train_gids
from roman_explorer.eval.knn import KNNScorer, l2_normalise
from roman_explorer.models.encoder import Encoder
from roman_explorer.train.artefact_head import CLASSES, ArtefactHead, predict_proba
from roman_explorer.train.ssl import embed

log = logging.getLogger(__name__)

# The artefact head is trained on balanced classes, but real artefacts are rare, so a plain
# argmax flags far too many ordinary objects. Only call an artefact when the head is confident.
ARTEFACT_MIN_PROB = 0.9

CATALOG_COLUMNS = [
    "gid",
    "shard",
    "row",
    "exposure_id",
    "x",
    "y",
    "ra",
    "dec",
    "healpix",
    "snr",
    "flux",
    "area",
    "ellipticity",
    "kind",
    "truth_type",
]


@dataclass
class CatalogPaths:
    root: Path

    @property
    def table(self) -> Path:
        return self.root / "catalog.parquet"

    @property
    def embeddings(self) -> Path:
        return self.root / "embeddings.npy"

    @property
    def bank(self) -> Path:
        return self.root / "bank_gids.npy"

    @property
    def bank_embeddings(self) -> Path:
        """Optional: an external kNN bank (used by real-data catalogs scored vs simulation)."""
        return self.root / "bank_embeddings.npy"

    @property
    def meta(self) -> Path:
        return self.root / "meta.json"


def assign_artefact_class(proba: np.ndarray, min_prob: float = ARTEFACT_MIN_PROB) -> np.ndarray:
    """Most likely class, falling back to "clean" unless an artefact class reaches min_prob."""
    best = proba.argmax(1)
    confident = proba[np.arange(len(proba)), best] >= min_prob
    return np.where(confident, np.array(CLASSES)[best], CLASSES[0])


def embed_all(encoder: Encoder, store: CutoutStore, batch: int = 4096) -> np.ndarray:
    out = []
    for s in range(0, len(store), batch):
        out.append(embed(encoder, store.stamps(np.arange(s, min(s + batch, len(store))))))
    return np.concatenate(out)


def knn_scores_excluding_self(emb: np.ndarray, bank_idx: np.ndarray, k: int = 10) -> np.ndarray:
    """Mean cosine distance to the k nearest bank vectors, never counting the object itself."""
    knn = KNNScorer(k=k + 1, metric="cosine").fit(emb[bank_idx])
    d, idx = knn.kneighbors(emb)
    is_self = bank_idx[idx] == np.arange(len(emb))[:, None]
    d = np.where(is_self, np.inf, d)
    return np.sort(d, axis=1)[:, :k].mean(axis=1)


def umap_coords(emb: np.ndarray, seed: int = 0) -> np.ndarray:
    import umap

    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.1,
        metric="cosine",
        random_state=seed,
        low_memory=True,
        compatibility_layout=True,
    )
    return reducer.fit_transform(emb).astype(np.float32)


def build_catalog(
    store: CutoutStore,
    split: pd.Series,
    encoder: Encoder,
    out_dir: Path,
    head: ArtefactHead | None = None,
    head_encoder: Encoder | None = None,
    model_name: str = "",
    head_model_name: str = "",
    n_bank: int = 50000,
    n_map: int = 40000,
    k: int = 10,
    seed: int = 0,
) -> pd.DataFrame:
    t0 = time.perf_counter()
    paths = CatalogPaths(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    emb = embed_all(encoder, store)
    log.info("embedded %d cutouts in %.0fs", len(emb), time.perf_counter() - t0)
    bank = np.sort(train_gids(store, split, n_bank, seed))
    scores = knn_scores_excluding_self(emb, bank, k=k)

    cat = store.index[CATALOG_COLUMNS].copy()
    cat["split"] = split.to_numpy()
    cat["anomaly_score"] = scores.astype(np.float32)
    cat["anomaly_pct"] = (pd.Series(scores).rank(pct=True) * 100).to_numpy(np.float32)

    if head is not None:
        # The artefact head may sit on a different encoder than the anomaly score: each
        # encoder is used for what it does best.
        head_emb = emb if head_encoder is None else embed_all(head_encoder, store)
        proba = predict_proba(head, head_emb)
        cat["artefact_class"] = assign_artefact_class(proba)
        cat["artefact_prob"] = proba.max(1).astype(np.float32)
        for i, c in enumerate(CLASSES):
            cat[f"p_{c}"] = proba[:, i].astype(np.float32)
    else:
        cat["artefact_class"] = "clean"
        cat["artefact_prob"] = np.float32(1.0)

    # UMAP subset: random sample + all top-1% anomalies so they are visible on the map
    rng = np.random.default_rng(seed)
    top = np.flatnonzero(cat["anomaly_pct"].to_numpy() >= 99.0)
    rest = rng.choice(len(cat), min(n_map, len(cat)), replace=False)
    subset = np.unique(np.concatenate([top, rest]))
    coords = umap_coords(emb[subset], seed)
    cat["map_x"] = np.float32(np.nan)
    cat["map_y"] = np.float32(np.nan)
    cat.loc[subset, "map_x"] = coords[:, 0]
    cat.loc[subset, "map_y"] = coords[:, 1]
    log.info("umap on %d points done at %.0fs", len(subset), time.perf_counter() - t0)

    cat.to_parquet(paths.table, index=False)
    np.save(paths.embeddings, l2_normalise(emb).astype(np.float16))
    np.save(paths.bank, bank)
    paths.meta.write_text(
        json.dumps(
            {
                "model": model_name,
                "head_model": (head_model_name or model_name) if head is not None else None,
                "n_objects": len(cat),
                "n_bank": len(bank),
                "k": k,
                "embedding_dim": int(emb.shape[1]),
                "has_artefact_head": head is not None,
                "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
    )
    return cat


def load_head(path: Path, dim_in: int) -> ArtefactHead:
    head = ArtefactHead(dim_in)
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    head.eval()
    return head
