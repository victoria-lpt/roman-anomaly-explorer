"""Non-deep baselines the learned encoder must beat.

- ``pca_iforest``: Isolation Forest on PCA features of asinh-stretched pixels.
- ``pca_knn``: kNN distance in the same PCA space.

Both are fitted on the training sky region only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from roman_explorer.data.transforms import to_model_input
from roman_explorer.eval.knn import KNNScorer


def _flat(stamps: np.ndarray) -> np.ndarray:
    return to_model_input(stamps).reshape(len(stamps), -1)


@dataclass
class PixelPCA:
    n_components: int = 64
    seed: int = 0

    def fit(self, stamps: np.ndarray) -> PixelPCA:
        self.pca = PCA(self.n_components, random_state=self.seed).fit(_flat(stamps))
        return self

    def embed(self, stamps: np.ndarray) -> np.ndarray:
        return self.pca.transform(_flat(stamps)).astype(np.float32)


class PCAIsolationForest:
    name = "pca_iforest"

    def __init__(self, n_components: int = 64, n_estimators: int = 300, seed: int = 0):
        self.params = {"n_components": n_components, "n_estimators": n_estimators, "seed": seed}
        self.pca = PixelPCA(n_components, seed)
        self.forest = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1)

    def fit(self, stamps: np.ndarray) -> PCAIsolationForest:
        self.forest.fit(self.pca.fit(stamps).embed(stamps))
        return self

    def score(self, stamps: np.ndarray) -> np.ndarray:
        return -self.forest.score_samples(self.pca.embed(stamps))


class PCAKNN:
    name = "pca_knn"

    def __init__(self, n_components: int = 64, k: int = 10, seed: int = 0):
        self.params = {"n_components": n_components, "k": k, "seed": seed}
        self.pca = PixelPCA(n_components, seed)
        self.knn = KNNScorer(k=k, metric="euclidean")

    def fit(self, stamps: np.ndarray) -> PCAKNN:
        self.knn.fit(self.pca.fit(stamps).embed(stamps))
        return self

    def score(self, stamps: np.ndarray) -> np.ndarray:
        return self.knn.score(self.pca.embed(stamps))


BASELINES: dict[str, type[PCAIsolationForest] | type[PCAKNN]] = {
    "pca_iforest": PCAIsolationForest,
    "pca_knn": PCAKNN,
}
