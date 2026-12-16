"""Read a Roman Level 2 calibrated image (ASDF) into plain arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Pixels the pipeline marks as unusable.
BAD_DQ = ("DO_NOT_USE", "NON_SCIENCE", "REFERENCE_PIXEL")


@dataclass
class RealImage:
    sci: np.ndarray  # float32, calibrated surface brightness
    bad: np.ndarray  # bool, pixels to ignore
    wcs: Any  # gwcs.WCS
    filter: str
    detector: str
    start_time: str

    def pix2sky(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ra, dec = self.wcs(np.asarray(x, float), np.asarray(y, float))
        return np.asarray(ra, float), np.asarray(dec, float)


def bad_pixel_mask(dq: np.ndarray) -> np.ndarray:
    from roman_datamodels.dqflags import pixel

    bits = 0
    for name in BAD_DQ:
        bits |= int(pixel[name])
    return (dq.astype(np.uint32) & bits) != 0


def read_cal(path: Path) -> RealImage:
    import roman_datamodels.datamodels as dm

    with dm.open(path) as m:
        sci = np.array(m.data, dtype=np.float32)
        bad = bad_pixel_mask(np.asarray(m.dq)) | ~np.isfinite(sci)
        return RealImage(
            sci=sci,
            bad=bad,
            wcs=m.meta.wcs,
            filter=str(m.meta.instrument.optical_element),
            detector=str(m.meta.instrument.detector),
            start_time=str(m.meta.exposure.start_time),
        )
