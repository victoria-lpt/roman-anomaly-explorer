"""Loading the cutout dataset (all shards) as one index + stamp store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SPIKE_DIST = 150.0  # px; unmatched detections this close to a bright source are spike fragments


class CutoutStore:
    """All cutouts of a filter: a concatenated index and lazily memory-mapped stamps.

    ``index`` has one row per cutout with a global integer position ``gid`` (row order).
    """

    def __init__(self, cutout_dir: Path):
        files = sorted(cutout_dir.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No cutout shards in {cutout_dir}")
        parts = []
        self._shards: dict[str, np.ndarray] = {}
        for pq in files:
            df = pd.read_parquet(pq)
            df["shard"] = pq.stem
            parts.append(df)
            self._shards[pq.stem] = np.load(pq.with_suffix(".npy"), mmap_mode="r")
        self.index = pd.concat(parts, ignore_index=True)
        self.index["gid"] = np.arange(len(self.index))
        self.index["kind"] = label_kind(self.index)

    def __len__(self) -> int:
        return len(self.index)

    def stamps(self, gids: np.ndarray | list[int]) -> np.ndarray:
        """Return float32 stamps (n, H, W) in sigma units for the given global ids."""
        rows = self.index.iloc[np.asarray(gids)]
        out = np.empty((len(rows), *self._stamp_shape()), dtype=np.float32)
        for k, (shard, row) in enumerate(zip(rows["shard"], rows["row"], strict=True)):
            out[k] = self._shards[shard][row]
        return out

    def _stamp_shape(self) -> tuple[int, int]:
        first = next(iter(self._shards.values()))
        return first.shape[1], first.shape[2]


def label_kind(index: pd.DataFrame) -> pd.Series:
    """Evaluation category per cutout: galaxy, star, spike (diffraction fragment) or other."""
    kind = pd.Series("other", index=index.index)
    kind[index["truth_type"] == "galaxy"] = "galaxy"
    kind[index["truth_type"] == "star"] = "star"
    spike = (index["truth_type"] == "unmatched") & (index["bright_dist"] < SPIKE_DIST)
    kind[spike] = "spike"
    return kind
