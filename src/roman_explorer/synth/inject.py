"""Controlled injections into sigma-unit cutouts for benchmarking and artefact labels.

Every injector returns a new stamp; the input is never modified. ``amp`` is the peak of the
injected component in units of the local background sigma, which is the ``strength`` used
for recovery curves.

Artefacts (instrumental): cosmic ray, satellite trail, hot column.
Anomalies (astrophysical-like, added to galaxy hosts): merger, point source on galaxy, arc.

Limitation: injected signal is noiseless (no added Poisson noise). At the strengths used
this is a small effect relative to the background noise, and it is noted in the docs.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

ARTEFACTS = ("cosmic_ray", "trail", "hot_column")
ANOMALIES = ("merger", "point_on_galaxy", "arc")


def _grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return yy.astype(np.float32), xx.astype(np.float32)


# --- artefacts ---------------------------------------------------------------------------


def cosmic_ray(stamp: np.ndarray, rng: np.random.Generator, amp: float) -> np.ndarray:
    """Short, sharp (not PSF-smoothed) random-walk track of 1-8 pixels."""
    out = stamp.copy()
    h, w = stamp.shape
    y, x = int(rng.integers(8, h - 8)), int(rng.integers(8, w - 8))
    step = rng.choice([-1, 0, 1], size=2)
    for _ in range(int(rng.integers(1, 9))):
        out[y, x] += amp * rng.uniform(0.5, 1.0)
        if rng.random() < 0.3:
            step = rng.choice([-1, 0, 1], size=2)
        y, x = int(np.clip(y + step[0], 0, h - 1)), int(np.clip(x + step[1], 0, w - 1))
    return out


def trail(stamp: np.ndarray, rng: np.random.Generator, amp: float) -> np.ndarray:
    """Straight satellite/asteroid trail crossing the stamp, Gaussian cross-section."""
    h, w = stamp.shape
    yy, xx = _grid(stamp.shape)
    theta = rng.uniform(0, np.pi)
    offset = rng.uniform(-20, 20)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    dist = (xx - cx) * np.sin(theta) - (yy - cy) * np.cos(theta) - offset
    width = rng.uniform(0.6, 1.2)
    return stamp + amp * np.exp(-0.5 * (dist / width) ** 2)


def hot_column(stamp: np.ndarray, rng: np.random.Generator, amp: float) -> np.ndarray:
    """A detector column (full or partial) with an elevated level."""
    out = stamp.copy()
    h, w = stamp.shape
    x = int(rng.integers(4, w - 4))
    length = int(rng.integers(16, h + 1))
    y0 = int(rng.integers(0, h - length + 1))
    out[y0 : y0 + length, x] += amp * rng.uniform(0.8, 1.2, size=length)
    return out


# --- anomalies ---------------------------------------------------------------------------


def source_mask(stamp: np.ndarray, thresh: float = 1.5) -> np.ndarray:
    """Soft mask of the central object's light, used to transplant sources without noise."""
    sm = ndimage.gaussian_filter(stamp, 1.0)
    labels, _ = ndimage.label(sm > thresh)
    c = labels[stamp.shape[0] // 2, stamp.shape[1] // 2]
    m = labels == c if c else sm > thresh
    m = ndimage.binary_dilation(m, iterations=2)
    return ndimage.gaussian_filter(m.astype(np.float32), 1.0)


def _transplant(
    host: np.ndarray, donor: np.ndarray, dy: float, dx: float, amp: float
) -> np.ndarray:
    """Add the (masked, peak-normalised) donor source to host at offset (dy, dx)."""
    src = donor * source_mask(donor)
    peak = float(src.max())
    if peak <= 0:
        return host.copy()
    src = ndimage.shift(src / peak, (dy, dx), order=1, mode="constant", cval=0.0)
    return host + amp * src


def merger(host: np.ndarray, donor: np.ndarray, rng: np.random.Generator, amp: float) -> np.ndarray:
    """A second galaxy 5-14 px from the host centre (close pair / merger-like)."""
    r, phi = rng.uniform(5, 14), rng.uniform(0, 2 * np.pi)
    return _transplant(host, donor, r * np.sin(phi), r * np.cos(phi), amp)


def point_on_galaxy(
    host: np.ndarray, psf: np.ndarray, rng: np.random.Generator, amp: float
) -> np.ndarray:
    """A point source (real star stamp as PSF) 1.5-5 px off the galaxy centre."""
    r, phi = rng.uniform(1.5, 5), rng.uniform(0, 2 * np.pi)
    return _transplant(host, psf, r * np.sin(phi), r * np.cos(phi), amp)


def arc(host: np.ndarray, rng: np.random.Generator, amp: float) -> np.ndarray:
    """A thin, PSF-smoothed arc around the centre (lensing-arc-like)."""
    h, w = host.shape
    yy, xx = _grid(host.shape)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    radius = rng.uniform(6, 14)
    rr = np.hypot(yy - cy, xx - cx)
    ang = np.arctan2(yy - cy, xx - cx)
    theta0, extent = rng.uniform(-np.pi, np.pi), np.deg2rad(rng.uniform(60, 150))
    dang = np.angle(np.exp(1j * (ang - theta0)))  # wrapped to [-pi, pi]
    profile = np.exp(-0.5 * ((rr - radius) / 0.8) ** 2) * np.exp(
        -0.5 * (dang / (extent / 2.5)) ** 2
    )
    profile = ndimage.gaussian_filter(profile, 0.7)
    return host + amp * profile / profile.max()


def log_uniform(rng: np.random.Generator, lo: float, hi: float, size: int) -> np.ndarray:
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size))
