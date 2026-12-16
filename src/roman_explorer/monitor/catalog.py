"""Score every real Roman cutout with the models behind an existing (simulated) catalog.

Rebuilt from scratch after each monitor run; embedding a few thousand cutouts takes seconds.

- Anomaly score: mean cosine distance to the 10 nearest real objects (excluding itself), so a
  new object is compared with everything seen so far. Until enough real objects exist, it is
  compared with the simulated training bank instead.
- Kind (galaxy, star, ...): real data has no truth, so each object takes the majority kind of
  its nearest simulated neighbours.
- Domain shift: each object's distance to the simulated training bank. Objects further away
  than 99% of held-out simulated objects are "out of domain"; the share of those per run is the
  monitor's drift metric.
- Artefacts: the head trained on injected simulated artefacts does not transfer to real images
  (it calls ordinary and crowded-field stars cosmic rays), so its probabilities are kept for
  inspection but no object is labelled or hidden as an artefact.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from roman_explorer.catalog import (
    CATALOG_COLUMNS,
    CatalogPaths,
    embed_all,
    knn_scores_excluding_self,
    load_head,
    umap_coords,
)
from roman_explorer.data.dataset import CutoutStore
from roman_explorer.eval.knn import KNNScorer, l2_normalise
from roman_explorer.models.encoder import Encoder
from roman_explorer.train.artefact_head import CLASSES, ArtefactHead, predict_proba

log = logging.getLogger(__name__)

MIN_REAL_BANK = 2000  # below this many real objects, score against the simulated bank
KIND_K = 15
DOMAIN_PCT = 99.0  # held-out simulated objects within this distance percentile count as in-domain
EXTRA_COLUMNS = ["program", "detector", "start_time", "filedate", "run_id", "ingested_at"]


def predict_kind(
    emb: np.ndarray, sim_emb: np.ndarray, sim_kind: np.ndarray, k: int = KIND_K
) -> np.ndarray:
    """Majority kind among the k nearest simulated objects (cosine)."""
    _, idx = KNNScorer(k=k, metric="cosine").fit(sim_emb).kneighbors(emb)
    votes = sim_kind[idx]
    out = np.empty(len(emb), dtype=object)
    for i, row in enumerate(votes):
        vals, counts = np.unique(row, return_counts=True)
        out[i] = vals[counts.argmax()]
    return out.astype(str)


def build_real_catalog(
    store: CutoutStore,
    sim_dir: Path,
    out_dir: Path,
    encoder: Encoder,
    head: ArtefactHead | None = None,
    head_encoder: Encoder | None = None,
    k: int = 10,
    cutout_dir: Path | None = None,
) -> pd.DataFrame:
    t0 = time.perf_counter()
    sim = CatalogPaths(sim_dir)
    sim_meta = json.loads(sim.meta.read_text())
    sim_emb = np.load(sim.embeddings).astype(np.float32)
    sim_cat = pd.read_parquet(sim.table, columns=["kind", "split", "anomaly_score"])
    paths = CatalogPaths(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    emb = embed_all(encoder, store)
    cat = store.index[[c for c in CATALOG_COLUMNS if c in store.index] + EXTRA_COLUMNS].copy()
    cat["split"] = "real"
    cat["kind"] = predict_kind(l2_normalise(emb), sim_emb, sim_cat["kind"].to_numpy())

    if len(emb) >= MIN_REAL_BANK:
        bank_source = "real"
        bank = np.arange(len(emb))
        scores = knn_scores_excluding_self(emb, bank, k=k)
        np.save(paths.bank, bank)
        paths.bank_embeddings.unlink(missing_ok=True)
    else:
        bank_source = "simulated"
        sim_bank = np.load(sim.bank)
        bank_emb = sim_emb[sim_bank]
        scores = KNNScorer(k=k, metric="cosine").fit(bank_emb).score(emb)
        np.save(paths.bank_embeddings, bank_emb.astype(np.float16))
        paths.bank.unlink(missing_ok=True)
    cat["anomaly_score"] = scores.astype(np.float32)
    cat["anomaly_pct"] = (pd.Series(scores).rank(pct=True) * 100).to_numpy(np.float32)

    # Held-out simulated objects' scores are their distances to the same simulated bank.
    # A downloaded reference catalog has only the bank, so it carries the threshold instead.
    if "domain_threshold" in sim_meta:
        domain_threshold = float(sim_meta["domain_threshold"])
    else:
        held_out = sim_cat.loc[sim_cat["split"] != "train", "anomaly_score"].to_numpy()
        domain_threshold = float(np.percentile(held_out, DOMAIN_PCT))
    sim_bank_emb = sim_emb[np.load(sim.bank)]
    cat["sim_distance"] = KNNScorer(k=k, metric="cosine").fit(sim_bank_emb).score(emb)
    cat["in_domain"] = cat["sim_distance"] <= domain_threshold

    if head is not None:
        head_emb = emb if head_encoder is None else embed_all(head_encoder, store)
        proba = predict_proba(head, head_emb)
        cat["artefact_class"] = "clean"  # not trusted on real data, see module docstring
        cat["artefact_prob"] = proba.max(1).astype(np.float32)
        for i, c in enumerate(CLASSES):
            cat[f"p_{c}"] = proba[:, i].astype(np.float32)
    else:
        cat["artefact_class"] = "clean"
        cat["artefact_prob"] = np.float32(1.0)

    cat["map_x"] = np.float32(np.nan)
    cat["map_y"] = np.float32(np.nan)
    if len(cat) >= 100:
        coords = umap_coords(emb)
        cat["map_x"], cat["map_y"] = coords[:, 0], coords[:, 1]

    cat.to_parquet(paths.table, index=False)
    np.save(paths.embeddings, l2_normalise(emb).astype(np.float16))
    runs = sorted(cat["run_id"].unique().tolist())
    paths.meta.write_text(
        json.dumps(
            {
                "model": sim_meta["model"],
                "head_model": sim_meta.get("head_model") if head is not None else None,
                "source": "real",
                "sim_catalog": sim_dir.name,
                "cutout_dir": str(cutout_dir) if cutout_dir else None,
                "bank": bank_source,
                "artefact_labels": False,
                "domain": {
                    "threshold": round(domain_threshold, 4),
                    "percentile": DOMAIN_PCT,
                    "in_domain_share": round(float(cat["in_domain"].mean()), 4),
                },
                "n_objects": len(cat),
                "n_exposures": int(cat["exposure_id"].nunique()),
                "k": k,
                "embedding_dim": int(emb.shape[1]),
                "has_artefact_head": head is not None,
                "last_run": int(runs[-1]) if runs else None,
                "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        )
    )
    took = time.perf_counter() - t0
    log.info("real catalog: %d objects, bank %s, %.0fs", len(cat), bank_source, took)
    return cat


__all__ = ["build_real_catalog", "load_head", "predict_kind"]
