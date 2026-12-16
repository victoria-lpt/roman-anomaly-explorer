"""Command-line entry point: `roman-explorer <command>`."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from roman_explorer.config import REPO_ROOT, load_config
from roman_explorer.hub import HUB_REPO, default_sim_catalog
from roman_explorer.process.cutouts import dir_size_bytes

REPO_ARTIFACTS = REPO_ROOT / "artifacts" / "baselines"


def _ingest_sim(args: argparse.Namespace) -> None:
    from roman_explorer.ingest.pipeline import run_ingest

    cfg = load_config(args.config)
    run_ingest(
        cfg, n_exposures=args.n, workers=args.workers, seed=args.seed, max_mbps=args.max_mbps
    )


def _stats(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    files = sorted(cfg.cutout_dir.glob("*.parquet"))
    if not files:
        print("No cutout shards yet.")
        return
    idx = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    size = dir_size_bytes(cfg.data_path)
    print(f"shards:        {len(files)}")
    print(f"cutouts:       {len(idx):,}")
    print(f"healpix cells: {idx['healpix'].nunique()}")
    print(f"disk:          {size / 1e9:.2f} GB of {cfg.disk_cap_gb:.1f} GB cap")
    print(f"bytes/cutout:  {size / len(idx):,.0f}")
    print("truth types:\n" + idx["truth_type"].value_counts().to_string())
    print("snr quantiles:\n" + idx["snr"].quantile([0.1, 0.5, 0.9, 0.99]).round(1).to_string())


def _load_split(cfg, store) -> pd.Series:
    """Map each cutout to its split via the saved HEALPix cell -> split table."""
    table = pd.read_parquet(cfg.data_path / "splits.parquet")
    split = store.index["healpix"].map(table.set_index("healpix")["split"])
    missing = split.isna().sum()
    if missing:
        logging.warning("%d cutouts in cells without a split (re-run prepare)", missing)
    return split.fillna("unassigned")


def _prepare(args: argparse.Namespace) -> None:
    from roman_explorer.data.dataset import CutoutStore
    from roman_explorer.data.splits import assign_splits, split_report

    cfg = load_config(args.config)
    store = CutoutStore(cfg.cutout_dir)
    split = assign_splits(store.index, seed=args.seed)
    table = pd.DataFrame({"healpix": store.index["healpix"], "split": split}).drop_duplicates()
    table.to_parquet(cfg.data_path / "splits.parquet", index=False)
    print(split_report(store.index, split).to_string())


def _benchmark(args: argparse.Namespace) -> None:
    from roman_explorer.data.dataset import CutoutStore
    from roman_explorer.eval.benchmark import build_benchmark, save_benchmark

    cfg = load_config(args.config)
    store = CutoutStore(cfg.cutout_dir)
    split = _load_split(cfg, store)
    for which in args.splits:
        x, meta = build_benchmark(
            store, split, which, n_normal=args.n_normal, n_per_type=args.n_per_type, seed=args.seed
        )
        save_benchmark(cfg.data_path / "benchmark", which, x, meta)
        print(f"{which}: {len(meta)} cutouts\n{meta['label'].value_counts().to_string()}")


def _baseline(args: argparse.Namespace) -> None:
    import mlflow
    import numpy as np

    from roman_explorer import tracking
    from roman_explorer.data.dataset import CutoutStore
    from roman_explorer.eval.run import evaluate
    from roman_explorer.models.baselines import BASELINES

    cfg = load_config(args.config)
    store = CutoutStore(cfg.cutout_dir)
    split = _load_split(cfg, store)
    train = store.index[(split == "train").to_numpy()]
    rng = np.random.default_rng(args.seed)
    gids = train["gid"].to_numpy()
    gids = gids[rng.choice(len(gids), min(args.n_train, len(gids)), replace=False)]

    bench_dir = cfg.data_path / "benchmark"
    tracking.setup("baselines")
    for method in args.methods:
        model = BASELINES[method](seed=args.seed)
        with mlflow.start_run(run_name=method):
            mlflow.log_params({**model.params, "n_train": len(gids), "method": method})
            mlflow.log_param(
                "benchmark_hash", tracking.file_hash(bench_dir / "val.npy", bench_dir / "test.npy")
            )
            model.fit(store.stamps(gids))
            for which in ("val", "test"):
                res = evaluate(model.score, bench_dir, which, REPO_ARTIFACTS / method)
                s = res["summary"]
                print(
                    f"{method} [{which}] AUROC {s['anomaly_auroc']:.3f} "
                    f"AUPRC {s['anomaly_auprc']:.3f} P@100 {s['anomaly_precision_at_100']:.2f}"
                )
                if which == "test":
                    print(res["per_type"].round(3).to_string())


def _print_eval(name: str, results: dict) -> None:
    for which, res in results.items():
        s = res["summary"]
        print(
            f"{name} [{which}] AUROC {s['anomaly_auroc']:.3f} "
            f"AUPRC {s['anomaly_auprc']:.3f} P@100 {s['anomaly_precision_at_100']:.2f}"
        )
    print(results["test"]["per_type"].round(3).to_string())


def _train_encoder(args: argparse.Namespace) -> None:
    import mlflow

    from roman_explorer import tracking
    from roman_explorer.data.dataset import CutoutStore
    from roman_explorer.eval.encoder_eval import evaluate_encoder, monitor_set
    from roman_explorer.train.ssl import SSLConfig, train_ssl

    cfg = load_config(args.config)
    store = CutoutStore(cfg.cutout_dir)
    split = _load_split(cfg, store)
    ssl_cfg = SSLConfig(
        augment=args.augment,
        epochs=args.epochs,
        batch_size=args.batch_size,
        samples_per_epoch=args.samples_per_epoch,
        seed=args.seed,
        threads=args.threads,
        bf16=not args.no_bf16,
    )
    name = args.run_name or f"simclr_{args.augment}_s{args.seed}"
    out_dir = REPO_ROOT / "artifacts" / "encoder" / name
    train_x = store.stamps(store.index.loc[(split == "train").to_numpy(), "gid"].to_numpy())
    if args.max_train:
        train_x = train_x[: args.max_train]

    tracking.setup("encoder")
    with mlflow.start_run(run_name=name):
        mlflow.log_params({**ssl_cfg.__dict__, "n_train": len(train_x)})
        encoder = train_ssl(
            train_x,
            ssl_cfg,
            out_dir,
            monitor=monitor_set(store, split),
            log_metric=mlflow.log_metric,
        )
        del train_x
        results = evaluate_encoder(
            encoder, store, split, cfg.data_path / "benchmark", out_dir / "eval", seed=args.seed
        )
        mlflow.log_artifact(str(out_dir / "encoder.pt"))
    _print_eval(name, results)


def _eval_encoder(args: argparse.Namespace) -> None:
    import mlflow
    import torch

    from roman_explorer import tracking
    from roman_explorer.data.dataset import CutoutStore
    from roman_explorer.eval.encoder_eval import evaluate_encoder
    from roman_explorer.models.encoder import Encoder
    from roman_explorer.train.ssl import load_encoder

    cfg = load_config(args.config)
    store = CutoutStore(cfg.cutout_dir)
    split = _load_split(cfg, store)
    if args.random_init:
        torch.manual_seed(args.seed)
        encoder, name = Encoder().eval(), f"random_init_s{args.seed}"
    else:
        encoder, name = load_encoder(args.ckpt), args.ckpt.parent.name
    tracking.setup("encoder")
    with mlflow.start_run(run_name=f"eval_{name}"):
        mlflow.log_params({"encoder": name, "seed": args.seed})
        out_dir = REPO_ROOT / "artifacts" / "encoder" / name / "eval"
        results = evaluate_encoder(
            encoder, store, split, cfg.data_path / "benchmark", out_dir, seed=args.seed
        )
    _print_eval(name, results)


def _artefact_head(args: argparse.Namespace) -> None:
    import json
    from collections.abc import Callable
    from functools import partial

    import mlflow
    import numpy as np
    import torch

    from roman_explorer import tracking
    from roman_explorer.data.dataset import CutoutStore
    from roman_explorer.eval.benchmark import load_benchmark
    from roman_explorer.models.baselines import PixelPCA
    from roman_explorer.train.artefact_head import build_training_set, evaluate_head, train_head
    from roman_explorer.train.ssl import embed, load_encoder

    cfg = load_config(args.config)
    store = CutoutStore(cfg.cutout_dir)
    split = _load_split(cfg, store)
    x, y = build_training_set(store, split, n_per_class=args.n_per_class, seed=args.seed)

    featurize: Callable[[np.ndarray], np.ndarray]
    if args.ckpt:
        encoder, name = load_encoder(args.ckpt), args.ckpt.parent.name
        featurize = partial(embed, encoder)
    else:
        pca, name = PixelPCA(64, args.seed).fit(x), "pca"
        featurize = pca.embed

    head = train_head(featurize(x), y, seed=args.seed)
    out_dir = REPO_ROOT / "artifacts" / "artefact_head" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), out_dir / "head.pt")

    tracking.setup("artefact_head")
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"features": name, "n_per_class": args.n_per_class, "seed": args.seed})
        for which in ("val", "test"):
            bx, bmeta = load_benchmark(cfg.data_path / "benchmark", which)
            res = evaluate_head(head, featurize, bx, bmeta)
            (out_dir / f"{which}.json").write_text(json.dumps(res, indent=2))
            mlflow.log_metrics(
                {
                    f"{which}/macro_f1": res["macro_f1"],
                    f"{which}/anomalies_flagged_as_artefact": res["anomalies_flagged_as_artefact"],
                }
            )
            f1 = {c: round(v["f1-score"], 3) for c, v in res["per_class"].items()}
            print(
                f"{name} [{which}] macro-F1 {res['macro_f1']:.3f} "
                f"anomalies→artefact {res['anomalies_flagged_as_artefact']:.3f} F1 {f1}"
            )


def _build_catalog(args: argparse.Namespace) -> None:
    from roman_explorer.catalog import build_catalog, load_head
    from roman_explorer.data.dataset import CutoutStore
    from roman_explorer.train.ssl import load_encoder

    cfg = load_config(args.config)
    store = CutoutStore(cfg.cutout_dir)
    split = _load_split(cfg, store)
    encoder = load_encoder(args.ckpt)
    head = head_encoder = None
    head_model = ""
    if args.head:
        # a head lives at artifacts/artefact_head/<encoder run>/head.pt
        head_model = args.head.parent.name
        head_ckpt = REPO_ROOT / "artifacts" / "encoder" / head_model / "encoder.pt"
        if head_model != args.ckpt.parent.name:
            head_encoder = load_encoder(head_ckpt)
        head = load_head(args.head, (head_encoder or encoder).dim)
    name = args.name or args.ckpt.parent.name
    cat = build_catalog(
        store,
        split,
        encoder,
        cfg.data_path / "catalog" / name,
        head=head,
        head_encoder=head_encoder,
        model_name=args.ckpt.parent.name,
        head_model_name=head_model,
        n_map=args.n_map,
    )
    print(f"catalog {name}: {len(cat):,} objects")


def _monitor(args: argparse.Namespace) -> None:
    from roman_explorer.monitor.run import (
        backfill_previews,
        real_cutout_dir,
        rebuild_catalog,
        run_monitor,
    )

    cfg = load_config(args.config)
    if args.backfill_previews:
        names = backfill_previews(cfg, args.max_mbps or None)
        print(f"fetched {len(names)} previews from MAST")
        return
    summary = run_monitor(
        cfg,
        n_images=args.images,
        max_mbps=args.max_mbps,
        since=args.since,
        dry_run=args.dry_run,
    )
    print(
        f"run {summary['run_id']}: {summary['available']} images since {summary['since']}, "
        f"{summary['new']} new, processed {len(summary['processed'])}, "
        f"{summary['cutouts']} cutouts"
    )
    if args.dry_run:
        for name in summary["chosen"]:
            print("  would fetch", name)
        return
    cut_dir = real_cutout_dir(cfg)
    if not (summary["processed"] or args.rebuild) or not any(cut_dir.glob("*.parquet")):
        return

    cat = rebuild_catalog(cfg, args.sim_catalog or default_sim_catalog(cfg.data_path))
    print(f"catalog real: {len(cat):,} objects from {cat['exposure_id'].nunique()} images")


def _app_config(cfg, catalog: str, max_mbps: float | None = None, frontend: bool = True):
    """Everything the API needs to serve one catalog (also used by the demo exporter)."""
    from roman_explorer.api.app import AppConfig
    from roman_explorer.api.monitor_jobs import MonitorSettings

    cat_dir = cfg.data_path / "catalog" / catalog
    meta = json.loads((cat_dir / "meta.json").read_text())
    model = meta["model"]
    head_model = meta.get("head_model") or model
    head = REPO_ROOT / "artifacts" / "artefact_head" / head_model / "head.pt"
    real = meta.get("source") == "real"
    return AppConfig(
        catalog_dir=cat_dir,
        cutout_dir=Path(meta["cutout_dir"]) if meta.get("cutout_dir") else cfg.cutout_dir,
        encoder_ckpt=REPO_ROOT / "artifacts" / "encoder" / model / "encoder.pt",
        head_ckpt=head if head.exists() else None,
        head_encoder_ckpt=REPO_ROOT / "artifacts" / "encoder" / head_model / "encoder.pt",
        preview_dir=cfg.data_path / "real" / "previews" if real else None,
        monitor=(
            MonitorSettings(
                cfg, meta.get("sim_catalog") or default_sim_catalog(cfg.data_path), max_mbps
            )
            if real and frontend
            else None
        ),
        artifacts_dir=REPO_ROOT / "artifacts",
        feedback_db=cat_dir / "feedback.sqlite",  # ids are per catalog
        frontend_dir=REPO_ROOT / "web" / "dist" if frontend else None,
    )


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from roman_explorer.api.app import create_app

    cfg = load_config(args.config)
    app = create_app(_app_config(cfg, args.catalog, args.max_mbps or None))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def _pack_models(args: argparse.Namespace) -> None:
    from roman_explorer.hub import pack_models

    cfg = load_config(args.config)
    summary = pack_models(
        cfg.data_path / "catalog" / args.sim_catalog,
        REPO_ROOT / "artifacts",
        Path(args.out),
        onnx=not args.no_onnx,
    )
    print(json.dumps(summary, indent=2))


def _download_models(args: argparse.Namespace) -> None:
    from roman_explorer.hub import download_models

    cfg = load_config(args.config)
    got = download_models(
        REPO_ROOT / "artifacts",
        cfg.data_path / "catalog",
        repo=args.repo,
        max_mbps=args.max_mbps or None,
        include_onnx=args.onnx,
    )
    print(f"downloaded {len(got)} files" if got else "models already up to date")


def _export_demo(args: argparse.Namespace) -> None:
    from roman_explorer.demo.snapshot import export_demo

    cfg = load_config(args.config)
    summary = export_demo(
        _app_config(cfg, args.catalog, frontend=False), Path(args.out), args.objects, args.seed
    )
    print(json.dumps(summary, indent=2))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="roman-explorer")
    parser.add_argument("--config", default=None, help="YAML config path")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("ingest-sim", help="stream simulated exposures into cutout shards")
    p.add_argument("-n", type=int, default=5, help="number of exposures")
    p.add_argument("--workers", type=int, default=2, help="parallel downloads (keep low)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--max-mbps",
        type=float,
        default=None,
        help="total download cap in Mbit/s, shared by all workers (default: unlimited)",
    )
    p.set_defaults(func=_ingest_sim)

    p = sub.add_parser("stats", help="summarise the local cutout dataset")
    p.set_defaults(func=_stats)

    p = sub.add_parser("prepare", help="assign HEALPix sky-region splits")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_prepare)

    p = sub.add_parser("benchmark", help="build injection benchmarks for val/test")
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--n-normal", type=int, default=4000)
    p.add_argument("--n-per-type", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_benchmark)

    p = sub.add_parser("baseline", help="fit and evaluate non-deep baselines")
    p.add_argument("--methods", nargs="+", default=["pca_iforest", "pca_knn"])
    p.add_argument("--n-train", type=int, default=50000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_baseline)

    p = sub.add_parser("train-encoder", help="train the SimCLR cutout encoder and evaluate it")
    p.add_argument("--augment", choices=["physics", "standard"], default="physics")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--samples-per-epoch", type=int, default=None)
    p.add_argument("--max-train", type=int, default=None, help="cap training set (smoke tests)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--no-bf16", action="store_true", help="train in float32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    p.set_defaults(func=_train_encoder)

    p = sub.add_parser("eval-encoder", help="evaluate a trained or random-init encoder")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", type=Path)
    g.add_argument("--random-init", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_eval_encoder)

    p = sub.add_parser("artefact-head", help="train and evaluate the artefact classifier")
    p.add_argument("--ckpt", type=Path, default=None, help="encoder checkpoint (default: PCA)")
    p.add_argument("--n-per-class", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_artefact_head)

    p = sub.add_parser("build-catalog", help="score every cutout for the web app")
    p.add_argument("--ckpt", type=Path, required=True, help="encoder checkpoint")
    p.add_argument(
        "--head", type=Path, default=None, help="artefact head checkpoint (may use another encoder)"
    )
    p.add_argument("--name", default=None, help="catalog name (default: encoder run name)")
    p.add_argument("--n-map", type=int, default=40000, help="points on the embedding map")
    p.set_defaults(func=_build_catalog)

    p = sub.add_parser("monitor", help="fetch a few new real Roman images from MAST and score them")
    p.add_argument("--images", type=int, default=3, help="max images to download (~200 MB each)")
    p.add_argument("--max-mbps", type=float, default=4.0, help="download cap in Mbit/s (0 = none)")
    p.add_argument("--since", default=None, help="ISO date; default: last run (or 7 days ago)")
    p.add_argument("--dry-run", action="store_true", help="only list what would be fetched")
    p.add_argument("--rebuild", action="store_true", help="rebuild the catalog even if nothing new")
    p.add_argument(
        "--sim-catalog",
        default=None,
        help="catalog whose models to use (default: final if built here, else reference)",
    )
    p.add_argument(
        "--backfill-previews",
        action="store_true",
        help="fetch MAST previews (~3 MB each) for images processed before previews existed",
    )
    p.set_defaults(func=_monitor)

    p = sub.add_parser("serve", help="run the web app (API + built frontend)")
    p.add_argument("--catalog", required=True, help="catalog name under data/catalog/")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8790)
    p.add_argument(
        "--max-mbps", type=float, default=4.0, help="download cap for the Fetch button (0 = none)"
    )
    p.set_defaults(func=_serve)

    p = sub.add_parser("download-models", help="fetch the trained models from Hugging Face")
    p.add_argument("--repo", default=HUB_REPO)
    p.add_argument("--max-mbps", type=float, default=4.0, help="download cap in Mbit/s (0 = none)")
    p.add_argument("--onnx", action="store_true", help="also fetch the ONNX versions")
    p.set_defaults(func=_download_models)

    p = sub.add_parser("pack-models", help="write the trained models for the Hugging Face repo")
    p.add_argument("--sim-catalog", default="final", help="simulated catalog to take the bank from")
    p.add_argument("--out", default=str(REPO_ROOT / "hub-models"))
    p.add_argument("--no-onnx", action="store_true", help="skip the ONNX export")
    p.set_defaults(func=_pack_models)

    p = sub.add_parser("export-demo", help="write a static snapshot for the browser-only demo")
    p.add_argument("--catalog", default="real", help="catalog name under data/catalog/")
    p.add_argument("--out", default=str(REPO_ROOT / "web" / "demo-data"))
    p.add_argument("--objects", type=int, default=6000, help="objects in the snapshot")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_export_demo)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
