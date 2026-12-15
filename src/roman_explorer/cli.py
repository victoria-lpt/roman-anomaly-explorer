"""Command-line entry point: `roman-explorer <command>`."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from roman_explorer.config import REPO_ROOT, load_config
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

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
