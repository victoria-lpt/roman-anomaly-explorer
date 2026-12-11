"""Cutout extraction and on-disk storage of per-exposure cutout shards."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

FLOAT16_MAX = 6.0e4  # stay inside float16 range; very bright cores are clipped


def in_bounds(sources: pd.DataFrame, shape: tuple[int, int], size: int, margin: int) -> np.ndarray:
    half = size // 2
    pad = max(half, margin)
    x, y = sources["x"].to_numpy(), sources["y"].to_numpy()
    return (x >= pad) & (x < shape[1] - pad) & (y >= pad) & (y < shape[0] - pad)


def extract(
    image: np.ndarray, rms: np.ndarray, xs: np.ndarray, ys: np.ndarray, size: int
) -> np.ndarray:
    """Cut size x size stamps centred on (x, y), in units of the local background sigma.

    Returns float16 array (n, size, size). Callers must ensure stamps are fully in bounds.
    """
    half = size // 2
    xi = np.round(xs).astype(int)
    yi = np.round(ys).astype(int)
    out = np.empty((len(xi), size, size), dtype=np.float16)
    for k, (x, y) in enumerate(zip(xi, yi, strict=True)):
        stamp = image[y - half : y + half, x - half : x + half] / rms[y, x]
        out[k] = np.clip(stamp, -FLOAT16_MAX, FLOAT16_MAX)
    return out


def shard_paths(cutout_dir: Path, exposure_id: str) -> tuple[Path, Path]:
    return cutout_dir / f"{exposure_id}.npy", cutout_dir / f"{exposure_id}.parquet"


def shard_exists(cutout_dir: Path, exposure_id: str) -> bool:
    return all(p.exists() for p in shard_paths(cutout_dir, exposure_id))


def write_shard(
    cutout_dir: Path, exposure_id: str, stamps: np.ndarray, index: pd.DataFrame
) -> None:
    """Write cutouts + index atomically (temp file, then rename) so reruns are idempotent."""
    cutout_dir.mkdir(parents=True, exist_ok=True)
    npy, pq = shard_paths(cutout_dir, exposure_id)
    tmp_npy, tmp_pq = npy.with_suffix(".npy.tmp"), pq.with_suffix(".parquet.tmp")
    with open(tmp_npy, "wb") as f:
        np.save(f, stamps)
    index.to_parquet(tmp_pq, index=False)
    os.replace(tmp_npy, npy)
    os.replace(tmp_pq, pq)  # parquet last: its presence marks a complete shard


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
