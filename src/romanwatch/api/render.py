"""Render sigma-unit cutouts to PNG with a chosen stretch and the magma colour map."""

from __future__ import annotations

import io

import numpy as np
from matplotlib import colormaps
from PIL import Image

STRETCHES = ("asinh", "linear", "log")
_LUT = (colormaps["magma"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def normalise(stamp: np.ndarray, stretch: str = "asinh") -> np.ndarray:
    """Map a sigma-unit stamp to [0, 1] for display."""
    x = np.asarray(stamp, dtype=np.float32)
    if stretch == "asinh":
        v = np.arcsinh(x / 3.0)
        lo, hi = np.arcsinh(-1.0 / 3.0), float(np.percentile(v, 99.8))
    elif stretch == "linear":
        v = x
        lo, hi = -2.0, float(np.percentile(x, 99.5))
    elif stretch == "log":
        v = np.log10(np.clip(x + 3.0, 1e-3, None))
        lo, hi = float(np.percentile(v, 1)), float(np.percentile(v, 99.8))
    else:
        raise ValueError(f"unknown stretch {stretch!r}")
    hi = max(hi, lo + 1e-3)
    return np.clip((v - lo) / (hi - lo), 0.0, 1.0)


def render_png(stamp: np.ndarray, stretch: str = "asinh", size: int = 128) -> bytes:
    rgb = _LUT[(normalise(stamp, stretch) * 255).astype(np.uint8)]
    img = Image.fromarray(rgb[::-1])  # origin lower: north up like astronomical displays
    if size != img.width:
        img = img.resize((size, size), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()
