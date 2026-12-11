"""Command-line entry point: `roman-explorer <command>`."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from roman_explorer.config import load_config
from roman_explorer.process.cutouts import dir_size_bytes


def _ingest_sim(args: argparse.Namespace) -> None:
    from roman_explorer.ingest.pipeline import run_ingest

    cfg = load_config(args.config)
    run_ingest(cfg, n_exposures=args.n, workers=args.workers, seed=args.seed)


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


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="roman-explorer")
    parser.add_argument("--config", default=None, help="YAML config path")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("ingest-sim", help="stream simulated exposures into cutout shards")
    p.add_argument("-n", type=int, default=5, help="number of exposures")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_ingest_sim)

    p = sub.add_parser("stats", help="summarise the local cutout dataset")
    p.set_defaults(func=_stats)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
