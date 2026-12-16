"""FastAPI backend for the Roman Anomaly Explorer web app.

All heavy work (embedding, scoring, UMAP) happens once in ``build_catalog``; the API only
reads the catalog, renders cutouts, runs similarity search, and scores "Try It" requests live
with the encoder.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from roman_explorer.api.feedback import LABELS, FeedbackStore
from roman_explorer.api.monitor_jobs import MAX_IMAGES, MonitorJobs, MonitorSettings
from roman_explorer.api.render import STRETCHES, render_png
from roman_explorer.catalog import CatalogPaths, load_head
from roman_explorer.data.dataset import CutoutStore
from roman_explorer.eval.knn import KNNScorer, l2_normalise
from roman_explorer.monitor.previews import preview_paths, read_preview_meta
from roman_explorer.synth import inject
from roman_explorer.train.artefact_head import CLASSES, predict_proba
from roman_explorer.train.ssl import embed, load_encoder

Injection = Literal["none", "arc", "merger", "point_on_galaxy", "trail", "cosmic_ray", "hot_column"]
Stretch = Literal["asinh", "linear", "log"]
Label = Literal["interesting", "normal", "artefact", "uncertain"]
INJECTIONS: tuple[str, ...] = get_args(Injection)


@dataclass
class AppConfig:
    catalog_dir: Path
    cutout_dir: Path
    encoder_ckpt: Path
    head_ckpt: Path | None
    artifacts_dir: Path
    feedback_db: Path
    frontend_dir: Path | None = None
    head_encoder_ckpt: Path | None = None  # encoder the artefact head was trained on
    monitor: MonitorSettings | None = None  # enables check/fetch buttons (real catalogs)
    preview_dir: Path | None = None  # downsampled full detector images (real catalogs)


class TryRequest(BaseModel):
    gid: int | None = None
    injection: Injection = "none"
    strength: float = Field(10.0, ge=0.0, le=200.0)
    seed: int = 0


class FetchRequest(BaseModel):
    images: int = Field(3, ge=1, le=MAX_IMAGES)


class FeedbackRequest(BaseModel):
    label: Label | None = None


assert set(get_args(Stretch)) == set(STRETCHES)
assert set(get_args(Label)) == set(LABELS)


class State:
    def __init__(self, cfg: AppConfig):
        paths = CatalogPaths(cfg.catalog_dir)
        self.cfg = cfg
        self.cat = pd.read_parquet(paths.table)
        self.meta = json.loads(paths.meta.read_text())
        self.emb = np.load(paths.embeddings).astype(np.float32)
        self.store = CutoutStore(cfg.cutout_dir)
        if len(self.store) != len(self.cat):
            raise RuntimeError("catalog and cutout store are out of sync; rebuild the catalog")
        self.encoder = load_encoder(cfg.encoder_ckpt)
        self.head_encoder = (
            load_encoder(cfg.head_encoder_ckpt)
            if cfg.head_encoder_ckpt and cfg.head_encoder_ckpt != cfg.encoder_ckpt
            else self.encoder
        )
        self.head = (
            load_head(cfg.head_ckpt, self.head_encoder.dim)
            if cfg.head_ckpt and cfg.head_ckpt.exists()
            else None
        )
        bank_emb = (
            np.load(paths.bank_embeddings).astype(np.float32)
            if paths.bank_embeddings.exists()
            else self.emb[np.load(paths.bank)]
        )
        self.knn = KNNScorer(k=int(self.meta.get("k", 10)), metric="cosine").fit(bank_emb)
        self.last_run = self.meta.get("last_run")
        self.sorted_scores = np.sort(self.cat["anomaly_score"].to_numpy())
        self.feedback = FeedbackStore(cfg.feedback_db)
        clean = (self.cat["artefact_class"] == "clean") & self.cat["kind"].isin(["galaxy", "star"])
        gal = self.cat[clean & (self.cat["kind"] == "galaxy")]
        self.hosts = gal.loc[gal["snr"].between(20, 500), "gid"].to_numpy()
        self.donors = gal.loc[gal["snr"].between(30, 1000), "gid"].to_numpy()
        stars = self.cat[clean & (self.cat["kind"] == "star")]
        self.psfs = stars.loc[stars["snr"].between(200, 2000), "gid"].to_numpy()

    # -- helpers -------------------------------------------------------------------------

    def row(self, gid: int) -> pd.Series:
        if not 0 <= gid < len(self.cat):
            raise HTTPException(404, f"object {gid} not found")
        return self.cat.iloc[gid]

    def percentile(self, score: float) -> float:
        return float(np.searchsorted(self.sorted_scores, score) / len(self.sorted_scores) * 100)

    def summary(self, r: pd.Series, feedback: str | None = None) -> dict:
        return {
            "gid": int(r["gid"]),
            "kind": r["kind"],
            "snr": round(float(r["snr"]), 1),
            "ra": round(float(r["ra"]), 6),
            "dec": round(float(r["dec"]), 6),
            "anomaly_score": round(float(r["anomaly_score"]), 4),
            "anomaly_pct": round(float(r["anomaly_pct"]), 2),
            "artefact_class": r["artefact_class"],
            "artefact_prob": round(float(r["artefact_prob"]), 3),
            "feedback": feedback,
            "is_new": self.last_run is not None and int(r.get("run_id", -1)) == self.last_run,
        }

    def neighbours(self, vec: np.ndarray, k: int, exclude: int | None = None) -> list[dict]:
        sims = self.emb @ l2_normalise(vec[None])[0]
        if exclude is not None:
            sims[exclude] = -np.inf
        top = np.argpartition(-sims, k)[:k]
        top = top[np.argsort(-sims[top])]
        fb = self.feedback.many([int(g) for g in top])
        return [
            self.summary(self.cat.iloc[g], fb.get(int(g)))
            | {"similarity": round(float(sims[g]), 4)}
            for g in top
        ]


def last_run_summary(cat: pd.DataFrame, last_run: int | None) -> dict | None:
    """What the most recent monitor run added (real-data catalogs only)."""
    if last_run is None or "run_id" not in cat:
        return None
    new = cat[cat["run_id"] == last_run]
    return {
        "run_id": int(last_run),
        "at": str(new["ingested_at"].iloc[0]) if len(new) else None,
        "n_objects": len(new),
        "n_images": int(new["exposure_id"].nunique()),
        "n_runs": int(cat["run_id"].nunique()),
        "in_domain_share": (
            round(float(new["in_domain"].mean()), 4) if "in_domain" in new and len(new) else None
        ),
    }


def domain_by_run(cat: pd.DataFrame) -> list[dict]:
    """Share of each run's objects that look like the simulated training data."""
    if "in_domain" not in cat or "run_id" not in cat:
        return []
    g = cat.groupby("run_id").agg(
        at=("ingested_at", "first"), n=("gid", "size"), in_domain=("in_domain", "mean")
    )
    return [
        {
            "run_id": int(r),
            "at": str(row["at"]),
            "n": int(row["n"]),
            "in_domain": round(float(row["in_domain"]), 4),
        }
        for r, row in g.iterrows()
    ]


def create_app(cfg: AppConfig) -> FastAPI:
    app = FastAPI(
        title="Nancy Grace Roman Anomaly Explorer",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    st = State(cfg)

    @lru_cache(maxsize=4096)
    def png(gid: int, stretch: str, size: int) -> bytes:
        return render_png(st.store.stamps([gid])[0], stretch, size)

    def reload_catalog() -> None:
        fresh = State(cfg)  # build fully, then swap, so requests never see a half-loaded state
        st.__dict__ = fresh.__dict__
        png.cache_clear()

    monitor = MonitorJobs(cfg.monitor, reload_catalog) if cfg.monitor else None

    def need_monitor() -> MonitorJobs:
        if monitor is None:
            raise HTTPException(404, "monitor is only available for the real-data catalog")
        return monitor

    def preview_meta(exposure_id: str) -> dict | None:
        return read_preview_meta(cfg.preview_dir, exposure_id) if cfg.preview_dir else None

    def exposure_rows(exposure_id: str) -> pd.DataFrame:
        rows = st.cat[st.cat["exposure_id"] == exposure_id]
        if rows.empty:
            raise HTTPException(404, f"image {exposure_id} not found")
        return rows

    @app.get("/api/exposures")
    def exposures() -> dict:
        cat = st.cat
        cols = {"n": ("gid", "size"), "top_pct": ("anomaly_pct", "max")}
        for c in ("program", "detector", "run_id", "ingested_at"):
            if c in cat:
                cols[c] = (c, "first")
        g = cat.groupby("exposure_id").agg(**cols).reset_index()
        if "ingested_at" in g:
            g = g.sort_values(["ingested_at", "exposure_id"], ascending=[False, True])
        items = []
        for r in g.to_dict(orient="records"):
            r["n"] = int(r["n"])
            r["n_top1"] = int(
                ((cat["exposure_id"] == r["exposure_id"]) & (cat["anomaly_pct"] >= 99)).sum()
            )
            r["preview"] = preview_meta(str(r["exposure_id"]))
            items.append({k: (int(v) if isinstance(v, np.integer) else v) for k, v in r.items()})
        return {"items": items}

    @app.get("/api/exposures/{exposure_id}")
    def exposure(exposure_id: str) -> dict:
        rows = exposure_rows(exposure_id)
        first = rows.iloc[0]
        return {
            "exposure_id": exposure_id,
            "program": str(first.get("program", "")),
            "detector": str(first.get("detector", "")),
            "run_id": int(first["run_id"]) if "run_id" in rows else None,
            "ingested_at": str(first.get("ingested_at", "")),
            "preview": preview_meta(exposure_id),
            "objects": {
                "gid": rows["gid"].astype(int).tolist(),
                "x": rows["x"].round(1).tolist(),
                "y": rows["y"].round(1).tolist(),
                "pct": rows["anomaly_pct"].round(2).tolist(),
            },
        }

    @app.get("/api/exposures/{exposure_id}/preview.jpg")
    def exposure_preview(exposure_id: str) -> FileResponse:
        exposure_rows(exposure_id)  # only images in the catalog, never arbitrary paths
        if cfg.preview_dir is None or preview_meta(exposure_id) is None:
            raise HTTPException(404, "no preview for this image")
        jpg, _ = preview_paths(cfg.preview_dir, exposure_id)
        return FileResponse(
            jpg, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"}
        )

    @app.get("/api/monitor")
    def monitor_status() -> dict:
        if monitor is None:
            return {"enabled": False}
        return {
            "enabled": True,
            "max_mbps": monitor.settings.max_mbps,
            "last_download": monitor.last_download(),
            "last_check": monitor._last_check,
            "job": monitor.job.__dict__,
        }

    @app.post("/api/monitor/check")
    def monitor_check() -> dict:
        try:
            return need_monitor().check(force=True)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(502, f"MAST query failed: {e}") from e

    @app.post("/api/monitor/fetch", status_code=202)
    def monitor_fetch(req: FetchRequest) -> dict:
        if not need_monitor().start_fetch(req.images):
            raise HTTPException(409, "a fetch is already running")
        return {"started": True, "images": req.images}

    @app.get("/api/overview")
    def overview() -> dict:
        cat = st.cat
        exposures = (
            cat.groupby("exposure_id")
            .agg(ra=("ra", "mean"), dec=("dec", "mean"), n=("gid", "size"))
            .reset_index()
        )
        shard_times = [p.stat().st_mtime for p in cfg.cutout_dir.glob("*.parquet")]
        top = cat[cat["artefact_class"] == "clean"].nlargest(12, "anomaly_score")
        return {
            "model": st.meta,
            "n_objects": len(cat),
            "n_exposures": int(cat["exposure_id"].nunique()),
            "kinds": cat["kind"].value_counts().to_dict(),
            "artefact_classes": cat["artefact_class"].value_counts().to_dict(),
            "latest_ingest": max(shard_times) if shard_times else None,
            "sky": exposures.round(4).to_dict(orient="records"),
            "top_anomalies": [st.summary(r) for _, r in top.iterrows()],
            "feedback": st.feedback.counts(),
            "source": st.meta.get("source", "simulated"),
            "artefact_labels": st.meta.get("artefact_labels", True),
            "domain": st.meta.get("domain"),
            "domain_by_run": domain_by_run(cat),
            "last_run": last_run_summary(cat, st.last_run),
        }

    @app.get("/api/anomalies")
    def anomalies(
        limit: int = Query(48, ge=1, le=200),
        offset: int = Query(0, ge=0),
        hide_artefacts: bool = True,
        kind: Literal["all", "galaxy", "star", "other", "spike"] = "all",
        min_snr: float = 0.0,
        max_snr: float = 1e9,
        new_only: bool = False,
    ) -> dict:
        cat = st.cat
        m = cat["snr"].between(min_snr, max_snr)
        if new_only and st.last_run is not None:
            m &= cat["run_id"] == st.last_run
        if hide_artefacts:
            m &= cat["artefact_class"] == "clean"
        if kind != "all":
            m &= cat["kind"] == kind
        sel = cat[m].sort_values("anomaly_score", ascending=False)
        page = sel.iloc[offset : offset + limit]
        fb = st.feedback.many(page["gid"].astype(int).tolist())
        return {
            "total": len(sel),
            "items": [st.summary(r, fb.get(int(r["gid"]))) for _, r in page.iterrows()],
        }

    @app.get("/api/objects/{gid}")
    def obj(gid: int) -> dict:
        r = st.row(gid)
        out = st.summary(r, st.feedback.get(gid))
        out |= {
            "exposure_id": r["exposure_id"],
            "x": round(float(r["x"]), 2),
            "y": round(float(r["y"]), 2),
            "flux": float(r["flux"]),
            "area": float(r["area"]),
            "ellipticity": round(float(r["ellipticity"]), 3),
            "split": r["split"],
            "truth_type": r["truth_type"],
            "in_domain": bool(r["in_domain"]) if "in_domain" in r.index else None,
            "has_preview": preview_meta(str(r["exposure_id"])) is not None,
            "sim_distance": round(float(r["sim_distance"]), 4)
            if "sim_distance" in r.index
            else None,
        }
        if "p_clean" in r.index:
            out["artefact_probs"] = {c: round(float(r[f"p_{c}"]), 4) for c in CLASSES}
        return out

    @app.get("/api/objects/{gid}/image.png")
    def image(
        gid: int,
        stretch: Stretch = "asinh",
        size: int = Query(128, ge=32, le=512),
    ) -> Response:
        st.row(gid)
        return Response(
            png(gid, stretch, size),
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/objects/{gid}/similar")
    def similar(gid: int, k: int = Query(20, ge=1, le=100)) -> dict:
        st.row(gid)
        return {"gid": gid, "items": st.neighbours(st.emb[gid], k, exclude=gid)}

    @app.put("/api/objects/{gid}/feedback")
    def set_feedback(gid: int, req: FeedbackRequest) -> dict:
        st.row(gid)
        st.feedback.set(gid, req.label, st.meta.get("model", ""))
        return {"gid": gid, "feedback": req.label}

    @app.get("/api/feedback.csv")
    def feedback_csv() -> Response:
        rows = st.feedback.all()
        fb = pd.DataFrame(rows, columns=["gid", "label", "model", "updated_at"])
        fb["updated_at"] = pd.to_datetime(fb["updated_at"], unit="s", utc=True).dt.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        cols = ["gid", "ra", "dec", "kind", "snr", "anomaly_pct", "artefact_class", "exposure_id"]
        out = fb.merge(st.cat[cols], on="gid", how="left")[cols + ["label", "model", "updated_at"]]
        return Response(
            out.to_csv(index=False, float_format="%.6g"),
            media_type="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="roman-anomaly-explorer-feedback.csv"'
            },
        )

    @app.get("/api/map")
    def embedding_map() -> Response:
        m = st.cat.dropna(subset=["map_x"])
        kinds = sorted(st.cat["kind"].unique())
        payload = {
            "kinds": kinds,
            "classes": list(CLASSES),
            "gid": m["gid"].astype(int).tolist(),
            "x": m["map_x"].round(3).tolist(),
            "y": m["map_y"].round(3).tolist(),
            "pct": m["anomaly_pct"].round(1).tolist(),
            "kind": m["kind"].map({k: i for i, k in enumerate(kinds)}).astype(int).tolist(),
            "cls": m["artefact_class"]
            .map({c: i for i, c in enumerate(CLASSES)})
            .astype(int)
            .tolist(),
        }
        return JSONResponse(payload, headers={"Cache-Control": "public, max-age=3600"})

    @app.post("/api/try")
    def try_it(req: TryRequest) -> dict:
        rng = np.random.default_rng(req.seed)
        gid = int(req.gid) if req.gid is not None else int(rng.choice(st.hosts))
        st.row(gid)
        base = st.store.stamps([gid])[0]
        a = float(req.strength)
        fn = {
            "none": lambda s: s,
            "arc": lambda s: inject.arc(s, rng, a),
            "merger": lambda s: inject.merger(
                s, st.store.stamps([rng.choice(st.donors)])[0], rng, a
            ),
            "point_on_galaxy": lambda s: inject.point_on_galaxy(
                s, st.store.stamps([rng.choice(st.psfs)])[0], rng, a
            ),
            "trail": lambda s: inject.trail(s, rng, a),
            "cosmic_ray": lambda s: inject.cosmic_ray(s, rng, a),
            "hot_column": lambda s: inject.hot_column(s, rng, a),
        }[req.injection]
        stamp = fn(base.copy()).astype(np.float32)
        vec = embed(st.encoder, stamp[None])
        score = float(st.knn.score(vec)[0])
        out: dict[str, object] = {
            "gid": gid,
            "injection": req.injection,
            "strength": a,
            "image": "data:image/png;base64,"
            + base64.b64encode(render_png(stamp, "asinh", 256)).decode(),
            "anomaly_score": round(score, 4),
            "anomaly_pct": round(st.percentile(score), 2),
            "base_anomaly_pct": round(float(st.cat.iloc[gid]["anomaly_pct"]), 2),
            "neighbours": st.neighbours(vec[0], 8),
        }
        if st.head is not None:
            hvec = vec if st.head_encoder is st.encoder else embed(st.head_encoder, stamp[None])
            proba = predict_proba(st.head, hvec)[0]
            out["artefact_probs"] = {
                c: round(float(p), 4) for c, p in zip(CLASSES, proba, strict=True)
            }
        return out

    @app.get("/api/insights")
    def insights() -> dict:
        return collect_insights(cfg.artifacts_dir)

    if cfg.frontend_dir and (cfg.frontend_dir / "index.html").exists():
        frontend = cfg.frontend_dir
        index = frontend / "index.html"
        app.mount("/assets", StaticFiles(directory=cfg.frontend_dir / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            if path.startswith("api/"):
                raise HTTPException(404)
            f = frontend / path
            return FileResponse(f if path and f.is_file() else index)

    return app


def _read_method(name: str, kind: str, eval_dir: Path) -> dict | None:
    summary = eval_dir / "test_summary.json"
    if not summary.exists():
        return None
    per_type = pd.read_csv(eval_dir / "test_per_type.csv")
    recovery = pd.read_csv(eval_dir / "test_recovery.csv")
    val = eval_dir / "val_summary.json"
    return {
        "name": name,
        "kind": kind,
        "test": json.loads(summary.read_text()),
        "val": json.loads(val.read_text()) if val.exists() else None,
        "per_type": per_type.round(4).to_dict(orient="records"),
        "recovery": recovery.round(4).fillna(-1).to_dict(orient="records"),
    }


def collect_insights(artifacts: Path) -> dict:
    methods = []
    for d in sorted((artifacts / "baselines").glob("*")):
        if m := _read_method(d.name, "baseline", d):
            methods.append(m)
    for d in sorted((artifacts / "encoder").glob("*")):
        if m := _read_method(d.name, "encoder", d / "eval"):
            methods.append(m)
    heads = []
    for d in sorted((artifacts / "artefact_head").glob("*")):
        f = d / "test.json"
        if f.exists():
            r = json.loads(f.read_text())
            heads.append(
                {
                    "name": d.name,
                    "macro_f1": r["macro_f1"],
                    "anomalies_flagged_as_artefact": r["anomalies_flagged_as_artefact"],
                    "f1": {c: v["f1-score"] for c, v in r["per_class"].items()},
                }
            )
    return {"methods": methods, "artefact_heads": heads}
