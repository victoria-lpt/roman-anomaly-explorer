"""Background estimation and source detection on a single detector image."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from astropy.convolution import convolve
from astropy.stats import SigmaClip
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import SourceCatalog, detect_sources, make_2dgaussian_kernel
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

from roman_explorer.config import DetectionConfig


@dataclass
class Detection:
    """Background-subtracted image, its local noise map and the detected source table."""

    image: np.ndarray  # background-subtracted, float32
    rms: np.ndarray  # local background sigma, float32
    sources: pd.DataFrame  # columns: x, y, flux, snr, area, ellipticity, semimajor_axis, peak


def detect(sci: np.ndarray, cfg: DetectionConfig, bad: np.ndarray | None = None) -> Detection:
    """Detect sources. ``bad`` marks unusable pixels; they are ignored and set to background."""
    if bad is not None:
        sci = np.where(bad, np.nan, sci)
    bkg = Background2D(
        sci,
        box_size=cfg.background_box,
        filter_size=3,
        sigma_clip=SigmaClip(sigma=3.0),
        bkg_estimator=MedianBackground(),
        mask=bad,
    )
    image = (sci - bkg.background).astype(np.float32)
    if bad is not None:
        image = inpaint(image, bad)
    rms = bkg.background_rms.astype(np.float32)

    kernel = make_2dgaussian_kernel(fwhm=2.0, size=5)
    smoothed = convolve(image, kernel)
    segm = detect_sources(smoothed, cfg.threshold_sigma * rms, n_pixels=cfg.min_pixels)
    if segm is None:
        return Detection(image, rms, pd.DataFrame(columns=_COLUMNS))

    cat = SourceCatalog(image, segm, convolved_data=smoothed)
    tbl = cat.to_table(
        columns=[
            "x_centroid",
            "y_centroid",
            "segment_flux",
            "area",
            "ellipticity",
            "semimajor_axis",
            "max_value",
        ]
    ).to_pandas()
    tbl.columns = _COLUMNS_NO_SNR
    tbl["area"] = tbl["area"].astype(float)
    xi = np.clip(np.round(tbl["x"]).astype(int), 0, sci.shape[1] - 1)
    yi = np.clip(np.round(tbl["y"]).astype(int), 0, sci.shape[0] - 1)
    tbl["snr"] = tbl["flux"] / (rms[yi, xi] * np.sqrt(tbl["area"]))
    tbl = tbl.dropna(subset=["x", "y"]).reset_index(drop=True)
    tbl["bright_dist"] = bright_source_distance(tbl)
    return Detection(image, rms, tbl[_COLUMNS])


def inpaint(image: np.ndarray, bad: np.ndarray, size: int = 5, max_iter: int = 10) -> np.ndarray:
    """Fill bad pixels with the mean of their good neighbours, growing inwards for larger holes.

    Leaving them at zero (or NaN) puts sharp black holes in cutouts that the encoder reads as
    structure.
    """
    out = np.where(bad, 0.0, image).astype(np.float32)
    good = (~bad).astype(np.float32)
    todo = bad.copy()
    for _ in range(max_iter):
        if not todo.any():
            break
        num = uniform_filter(out * good, size)
        den = uniform_filter(good, size)
        fill = todo & (den > 0)
        out[fill] = num[fill] / den[fill]
        good[fill] = 1.0
        todo &= ~fill
    out[todo] = 0.0
    return out


_COLUMNS_NO_SNR = ["x", "y", "flux", "area", "ellipticity", "semimajor_axis", "peak"]
_COLUMNS = [
    "x",
    "y",
    "flux",
    "snr",
    "area",
    "ellipticity",
    "semimajor_axis",
    "peak",
    "bright_dist",
]

BRIGHT_SNR = 1000.0  # sources this bright cast diffraction spikes that fragment into detections


def bright_source_distance(sources: pd.DataFrame, bright_snr: float = BRIGHT_SNR) -> np.ndarray:
    """Distance (px) from each source to the nearest *other* very bright source (inf if none).

    Small distances flag likely diffraction-spike fragments and halo contamination.
    """
    dist = np.full(len(sources), np.inf)
    bright = sources.index[sources["snr"] >= bright_snr].to_numpy()
    if len(bright) == 0:
        return dist
    tree = cKDTree(sources.loc[bright, ["x", "y"]].to_numpy())
    k = min(2, len(bright))
    d, j = tree.query(sources[["x", "y"]].to_numpy(), k=k)
    d, j = d.reshape(len(sources), k), j.reshape(len(sources), k)
    is_self = bright[j] == sources.index.to_numpy()[:, None]
    d = np.where(is_self, np.inf, d)
    return d.min(axis=1)


def match_truth(
    sources: pd.DataFrame, truth: pd.DataFrame, shape: tuple[int, int], radius: float
) -> pd.DataFrame:
    """Attach a truth object to each detection.

    The match radius is ``max(radius, semimajor_axis)`` so extended galaxies, whose light-
    weighted centroid can sit several pixels from the catalogue position, still match.
    Truth coordinates must already be 0-based. Unmatched detections get obj_type "unmatched".
    Matching is for evaluation labels only; it is never used as a training signal.
    """
    out = sources.copy()
    inside = truth[
        (truth.x >= 0) & (truth.x < shape[1]) & (truth.y >= 0) & (truth.y < shape[0])
    ].reset_index(drop=True)
    out["truth_id"] = -1
    out["truth_type"] = "unmatched"
    out["truth_flux"] = np.nan
    out["match_dist"] = np.nan
    if inside.empty or out.empty:
        return out
    # Among truth objects within the radius, prefer the brightest: faint neighbours should
    # not steal the label of the object that dominates the detection.
    tree = cKDTree(inside[["x", "y"]].to_numpy())
    radii = np.maximum(radius, out["semimajor_axis"].fillna(0).to_numpy())
    for i, nbrs in enumerate(tree.query_ball_point(out[["x", "y"]].to_numpy(), r=radii)):
        if not nbrs:
            continue
        j = nbrs[int(np.argmax(inside["flux"].to_numpy()[nbrs]))]
        out.loc[i, "truth_id"] = int(inside.at[j, "object_id"])
        out.loc[i, "truth_type"] = inside.at[j, "obj_type"]
        out.loc[i, "truth_flux"] = float(inside.at[j, "flux"])
        out.loc[i, "match_dist"] = float(
            np.hypot(inside.at[j, "x"] - out.at[i, "x"], inside.at[j, "y"] - out.at[i, "y"])
        )
    return out
