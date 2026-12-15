"""Render examples of each benchmark label (asinh stretch) for visual QA of injections."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from roman_explorer.config import load_config
from roman_explorer.eval.benchmark import load_benchmark


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default="artifacts/qa/benchmark_examples.png")
    ap.add_argument("--per-label", type=int, default=7)
    args = ap.parse_args()

    x, meta = load_benchmark(load_config().data_path / "benchmark", args.split)
    labels = list(meta["label"].unique())
    rng = np.random.default_rng(1)
    n = args.per_label
    fig, axes = plt.subplots(len(labels), n, figsize=(n * 1.2, len(labels) * 1.3))
    for r, lb in enumerate(labels):
        idx = np.flatnonzero(meta["label"].to_numpy() == lb)
        idx = idx[rng.choice(len(idx), min(n, len(idx)), replace=False)]
        # sort by strength so the row reads weak -> strong
        idx = idx[np.argsort(meta["strength"].to_numpy()[idx])]
        for c in range(n):
            ax = axes[r, c]
            ax.set_axis_off()
            if c < len(idx):
                ax.imshow(np.arcsinh(x[idx[c]] / 3), cmap="magma", origin="lower")
                s = meta["strength"].iloc[idx[c]]
                if np.isfinite(s):
                    ax.set_title(f"{s:.0f}σ", fontsize=6)
        axes[r, 0].text(-0.1, 0.5, lb, transform=axes[r, 0].transAxes, ha="right", va="center")
    fig.suptitle(f"Injection benchmark ({args.split}), weak → strong", fontsize=10)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=60, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
