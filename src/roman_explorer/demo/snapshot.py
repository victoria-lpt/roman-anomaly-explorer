"""Static snapshot of a catalog for the browser-only demo (no server).

Writes everything the web app needs as plain files: object table, cutout stamps, embeddings,
the kNN bank, the JSON the API would return for the overview, images and insights, the
full-image previews, and the two ONNX models. The web app's static client reads these and
runs Try It and similarity search in the browser.

Layout of ``out``::

    meta.json            sizes, model names, Try It pools, colour map, score table
    overview.json        /api/overview (counts are for the whole catalog)
    exposures.json       /api/exposures
    insights.json        /api/insights
    objects.json         one column per field, one row per object in the snapshot
    stamps/NNN.bin       float16 stamps, SHARD objects per file, in objects.json order
    embeddings.bin       float16 L2-normalised embeddings, same order
    bank.bin             float16 L2-normalised kNN bank, for scoring Try It stamps
    scores.bin           float32 sorted catalog scores (or quantiles), for percentiles
    previews/<id>.jpg    downsampled full detector images (real catalogs)
    models/*.onnx        anomaly encoder, artefact encoder + head
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from roman_explorer.api.app import AppConfig, create_app
from roman_explorer.api.render import _LUT
from roman_explorer.catalog import CatalogPaths, load_head
from roman_explorer.data.dataset import CutoutStore
from roman_explorer.demo import onnx_models
from roman_explorer.eval.knn import l2_normalise
from roman_explorer.monitor.previews import preview_paths
from roman_explorer.train.artefact_head import CLASSES
from roman_explorer.train.ssl import load_encoder

log = logging.getLogger(__name__)

SHARD = 256  # stamps per file (2 MB)
MAX_SCORES = 20001  # above this, store score quantiles instead of every score
TOP_PCT = 95.0  # every object at or above this percentile is always included


def select_objects(cat: pd.DataFrame, n: int, always: list[int], seed: int = 0) -> np.ndarray:
    """All of the top few percent plus a random sample of the rest, sorted by gid.

    Only objects with map coordinates are sampled, so every object shows on the map.
    """
    keep = set(cat.loc[cat["anomaly_pct"] >= TOP_PCT, "gid"].astype(int)) | set(always)
    rest = cat.loc[cat["map_x"].notna() & ~cat["gid"].isin(keep), "gid"].to_numpy()
    k = max(0, min(n - len(keep), len(rest)))
    rng = np.random.default_rng(seed)
    keep |= set(rng.choice(rest, k, replace=False).astype(int).tolist())
    return np.sort(np.fromiter(keep, dtype=np.int64))


def try_pools(cat: pd.DataFrame) -> dict[str, list[int]]:
    """Hosts, merger donors and PSF stars for Try It, with the same rules as the API."""
    clean = (cat["artefact_class"] == "clean") & cat["kind"].isin(["galaxy", "star"])
    gal = cat[clean & (cat["kind"] == "galaxy")]
    stars = cat[clean & (cat["kind"] == "star")]
    return {
        "hosts": gal.loc[gal["snr"].between(20, 500), "gid"].astype(int).tolist(),
        "donors": gal.loc[gal["snr"].between(30, 1000), "gid"].astype(int).tolist(),
        "psfs": stars.loc[stars["snr"].between(200, 2000), "gid"].astype(int).tolist(),
    }


def object_columns(sub: pd.DataFrame, exposure_ids: list[str], last_run: int | None) -> dict:
    """Columnar object table; values rounded like the API's responses."""
    pos = {e: i for i, e in enumerate(exposure_ids)}

    def col(name: str, digits: int | None = None) -> list:
        v = sub[name]
        return (v.round(digits) if digits is not None else v).tolist()

    out: dict[str, object] = {
        "gid": sub["gid"].astype(int).tolist(),
        "exposure": sub["exposure_id"].map(pos).astype(int).tolist(),
        "x": col("x", 2),
        "y": col("y", 2),
        "ra": col("ra", 6),
        "dec": col("dec", 6),
        "snr": col("snr", 1),
        "flux": sub["flux"].astype(float).tolist(),
        "area": sub["area"].astype(float).tolist(),
        "ellipticity": col("ellipticity", 3),
        "kind": col("kind"),
        "truth_type": col("truth_type"),
        "split": col("split"),
        "anomaly_score": col("anomaly_score", 4),
        "anomaly_pct": col("anomaly_pct", 2),
        "artefact_class": col("artefact_class"),
        "artefact_prob": col("artefact_prob", 3),
        "map_x": col("map_x", 3),
        "map_y": col("map_y", 3),
        "is_new": (
            (sub["run_id"] == last_run).tolist()
            if last_run is not None and "run_id" in sub
            else [False] * len(sub)
        ),
    }
    if "p_clean" in sub:
        out["probs"] = {c: col(f"p_{c}", 4) for c in CLASSES}
    if "in_domain" in sub:
        out["in_domain"] = sub["in_domain"].astype(bool).tolist()
    if "sim_distance" in sub:
        out["sim_distance"] = col("sim_distance", 4)
    return out


def _f16(path: Path, a: np.ndarray) -> None:
    path.write_bytes(np.ascontiguousarray(a, dtype="<f2").tobytes())


def export_demo(cfg: AppConfig, out: Path, n_objects: int = 6000, seed: int = 0) -> dict:
    t0 = time.perf_counter()
    if out.exists():
        shutil.rmtree(out)
    (out / "stamps").mkdir(parents=True)
    paths = CatalogPaths(cfg.catalog_dir)
    meta = json.loads(paths.meta.read_text())
    cat = pd.read_parquet(paths.table)
    emb = np.load(paths.embeddings)
    store = CutoutStore(cfg.cutout_dir)

    client = TestClient(create_app(cfg))
    overview = client.get("/api/overview").json()
    exposures = client.get("/api/exposures").json()
    insights = client.get("/api/insights").json()

    sel = select_objects(cat, n_objects, [o["gid"] for o in overview["top_anomalies"]], seed)
    sub = cat.iloc[sel]
    exposure_ids = [e["exposure_id"] for e in exposures["items"]]
    objects = object_columns(sub, exposure_ids, meta.get("last_run"))
    (out / "objects.json").write_text(json.dumps(objects, separators=(",", ":")))

    stamps = store.stamps(sel)
    for i in range(0, len(sel), SHARD):
        _f16(out / "stamps" / f"{i // SHARD:03d}.bin", stamps[i : i + SHARD])
    _f16(out / "embeddings.bin", l2_normalise(emb[sel].astype(np.float32)))

    bank = (
        np.load(paths.bank_embeddings).astype(np.float32)
        if paths.bank_embeddings.exists()
        else emb[np.load(paths.bank)].astype(np.float32)
    )
    _f16(out / "bank.bin", l2_normalise(bank))

    scores = np.sort(cat["anomaly_score"].to_numpy(np.float32))
    exact = len(scores) <= MAX_SCORES
    if not exact:
        scores = np.quantile(scores, np.linspace(0, 1, MAX_SCORES)).astype(np.float32)
    (out / "scores.bin").write_bytes(scores.astype("<f4").tobytes())

    n_previews = 0
    if cfg.preview_dir is not None:
        (out / "previews").mkdir()
        for e in exposures["items"]:
            if e.get("preview"):
                jpg, _ = preview_paths(cfg.preview_dir, e["exposure_id"])
                shutil.copy(jpg, out / "previews" / f"{e['exposure_id']}.jpg")
                n_previews += 1

    enc = load_encoder(cfg.encoder_ckpt)
    head_enc = load_encoder(cfg.head_encoder_ckpt or cfg.encoder_ckpt)
    models = {"anomaly": out / "models" / "anomaly.onnx"}
    onnx_models.export(onnx_models.AnomalyNet(enc), models["anomaly"], "embedding")
    check = {
        "anomaly": onnx_models.max_abs_diff(
            onnx_models.AnomalyNet(enc), models["anomaly"], stamps[:32]
        )
    }
    if cfg.head_ckpt is not None and cfg.head_ckpt.exists():
        net = onnx_models.ArtefactNet(head_enc, load_head(cfg.head_ckpt, head_enc.dim))
        models["artefact"] = out / "models" / "artefact.onnx"
        onnx_models.export(net, models["artefact"], "probs")
        check["artefact"] = onnx_models.max_abs_diff(net, models["artefact"], stamps[:32])

    in_sel = set(sel.tolist())
    pools = {k: [g for g in v if g in in_sel] for k, v in try_pools(cat).items()}
    overview["demo"] = {"n_objects": len(sel), "built_at": time.strftime("%Y-%m-%d")}
    info = {
        "catalog": meta,
        "n_objects": len(sel),
        "shard": SHARD,
        "stamp_size": int(stamps.shape[1]),
        "dim": int(emb.shape[1]),
        "n_bank": len(bank),
        "k": int(meta.get("k", 10)),
        "scores_exact": exact,
        "n_scores": len(scores),
        "classes": list(CLASSES),
        "models": sorted(models),
        "pools": pools,
        "lut": _LUT.tolist(),
        "onnx_max_abs_diff": check,
    }
    for name, payload in [
        ("meta", info),
        ("overview", overview),
        ("exposures", exposures),
        ("insights", insights),
    ]:
        (out / f"{name}.json").write_text(json.dumps(payload, separators=(",", ":")))

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    log.info("demo snapshot in %.0fs", time.perf_counter() - t0)
    return {
        "objects": len(sel),
        "previews": n_previews,
        "megabytes": round(size / 1e6, 1),
        "onnx_max_abs_diff": check,
        "pools": {k: len(v) for k, v in pools.items()},
    }
