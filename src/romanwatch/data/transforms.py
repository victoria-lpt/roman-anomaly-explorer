"""Model-input normalisation shared by baselines, the encoder and the app."""

from __future__ import annotations

import numpy as np

ASINH_SOFTENING = 3.0  # sigma; linear below, logarithmic above
ASINH_SCALE = 4.0  # keeps typical values roughly within [-1, 3]


def to_model_input(stamps: np.ndarray) -> np.ndarray:
    """Sigma-unit stamps -> asinh-stretched float32 (same shape)."""
    x = np.asarray(stamps, dtype=np.float32)
    return np.arcsinh(x / ASINH_SOFTENING) / ASINH_SCALE
