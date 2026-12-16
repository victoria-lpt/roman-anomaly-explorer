"""Sky-region splits: every HEALPix cell goes wholly to train, val or test.

Overlapping, dithered exposures observe the same objects, so splitting by cutout would leak
objects between train and test. Splitting by sky cell prevents that.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def assign_splits(
    index: pd.DataFrame,
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> pd.Series:
    """Assign each cutout a split by shuffling HEALPix cells and filling splits by count."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    counts = index.groupby("healpix").size()
    cells = np.random.default_rng(seed).permutation(counts.index.to_numpy())
    cum = np.cumsum(counts.loc[cells].to_numpy()) / counts.sum()
    bounds = np.cumsum(fractions)
    # A cell belongs to the first split whose cumulative boundary its midpoint falls under.
    mid = cum - counts.loc[cells].to_numpy() / counts.sum() / 2
    which = np.searchsorted(bounds, mid, side="right").clip(0, 2)
    cell_split = pd.Series(np.array(SPLITS)[which], index=cells)
    return index["healpix"].map(cell_split).rename("split")


def split_report(index: pd.DataFrame, split: pd.Series) -> pd.DataFrame:
    """Per-split counts, cell counts and kind proportions; asserts cells are disjoint."""
    df = index.assign(split=split)
    cells = df.groupby("split")["healpix"].apply(set)
    for a in SPLITS:
        for b in SPLITS:
            if a < b and a in cells and b in cells:
                assert not (cells[a] & cells[b]), f"HEALPix cells shared by {a} and {b}"
    rep = df.groupby("split").agg(cutouts=("gid", "size"), cells=("healpix", "nunique"))
    kinds = pd.crosstab(df["split"], df["kind"], normalize="index").round(3)
    return rep.join(kinds)
