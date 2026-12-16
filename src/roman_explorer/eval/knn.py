"""k-nearest-neighbour anomaly scoring and similarity search over an embedding bank.

Exact search with batched matrix products: at <1M vectors this is fast and avoids an
approximate index (FAISS) and its recall trade-offs.
"""

from __future__ import annotations

import numpy as np


def l2_normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class KNNScorer:
    """Anomaly score = mean distance to the k nearest bank vectors.

    metric="cosine" (for learned embeddings) or "euclidean" (for PCA features).
    """

    def __init__(self, k: int = 10, metric: str = "cosine", batch: int = 2048):
        if metric not in ("cosine", "euclidean"):
            raise ValueError(metric)
        self.k, self.metric, self.batch = k, metric, batch
        self.bank: np.ndarray | None = None

    def fit(self, bank: np.ndarray) -> KNNScorer:
        bank = np.asarray(bank, dtype=np.float32)
        self.bank = l2_normalise(bank) if self.metric == "cosine" else bank
        self._bank_sq = (self.bank**2).sum(1)
        return self

    def kneighbors(self, x: np.ndarray, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (distances, indices) of the k nearest bank vectors, ascending."""
        assert self.bank is not None, "call fit first"
        k = k or self.k
        x = np.asarray(x, dtype=np.float32)
        if self.metric == "cosine":
            x = l2_normalise(x)
        dists, idxs = [], []
        for s in range(0, len(x), self.batch):
            q = x[s : s + self.batch]
            if self.metric == "cosine":
                d = 1.0 - q @ self.bank.T
            else:
                d = np.sqrt(
                    np.maximum((q**2).sum(1)[:, None] - 2 * q @ self.bank.T + self._bank_sq, 0)
                )
            part = np.argpartition(d, k - 1, axis=1)[:, :k]
            pd_ = np.take_along_axis(d, part, axis=1)
            order = np.argsort(pd_, axis=1)
            idxs.append(np.take_along_axis(part, order, axis=1))
            dists.append(np.take_along_axis(pd_, order, axis=1))
        return np.concatenate(dists), np.concatenate(idxs)

    def score(self, x: np.ndarray) -> np.ndarray:
        d, _ = self.kneighbors(x)
        return d.mean(axis=1)
