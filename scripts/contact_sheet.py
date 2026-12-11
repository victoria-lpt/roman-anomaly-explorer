"""Render a contact sheet of random cutouts per truth type (asinh stretch) for visual QA."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from roman_explorer.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/img/phase0_contact_sheet.png")
    ap.add_argument("--per-type", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config()
    rows = []
    for pq in sorted(cfg.cutout_dir.glob("*.parquet")):
        idx = pd.read_parquet(pq)
        stamps = np.load(pq.with_suffix(".npy"), mmap_mode="r")
        idx["stamp"] = list(stamps[idx["row"].to_numpy()])
        rows.append(idx)
    df = pd.concat(rows, ignore_index=True)

    rng = np.random.default_rng(0)
    types = [t for t in ["galaxy", "star", "transient", "unmatched"] if t in set(df.truth_type)]
    fig, axes = plt.subplots(
        len(types), args.per_type, figsize=(args.per_type * 1.3, len(types) * 1.45)
    )
    axes = np.atleast_2d(axes)
    for r, t in enumerate(types):
        sub = df[df.truth_type == t]
        pick = sub.iloc[rng.choice(len(sub), min(args.per_type, len(sub)), replace=False)]
        for c in range(args.per_type):
            ax = axes[r, c]
            ax.set_axis_off()
            if c < len(pick):
                s = pick.iloc[c]
                ax.imshow(
                    np.arcsinh(np.asarray(s.stamp, dtype=np.float32) / 3),
                    cmap="magma",
                    origin="lower",
                )
                ax.set_title(f"snr {s.snr:.0f}", fontsize=6)
        axes[r, 0].text(
            -0.15, 0.5, t, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9
        )
    fig.suptitle("Phase 0 cutouts (64x64, asinh stretch)", fontsize=10)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=80, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
