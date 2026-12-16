"""Find new Roman WFI calibrated detector images in MAST.

Only metadata is queried here; images are downloaded later, one at a time and bandwidth-capped.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from urllib.parse import quote

import numpy as np

MAST_RETRIEVE = "https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product?product_name="


@dataclass(frozen=True)
class RomanImage:
    """One calibrated (Level 2) WFI detector image in MAST."""

    name: str  # file set name, e.g. r0100601001001005001_0001_wfi01_f158
    program: str
    detector: str
    filedate: str  # ISO time MAST processed the file; used as the polling watermark
    start_time: str  # exposure start, ISO

    @property
    def cal_url(self) -> str:
        return MAST_RETRIEVE + quote(f"{self.name}/{self.name}_cal.asdf", safe="")


def query_new(since: str, optical_element: str = "F158", limit: int = 20000) -> list[RomanImage]:
    """Detector-level WFI images in one filter processed at or after ``since`` (ISO date)."""
    from astroquery.mast import MastMissions

    rows = MastMissions(mission="roman").query_criteria(
        dataset_category="detector",
        exposure_type="WFI_IMAGE",
        optical_element=optical_element,
        filedate=f">={since}",
        limit=limit,
        select_cols=["fileSetName", "program", "detector", "filedate", "exposure_start_time"],
    )
    return [
        RomanImage(
            name=str(r["fileSetName"]),
            program=str(r["program"]),
            detector=str(r["detector"]),
            filedate=str(r["filedate"]),
            start_time=str(r["exposure_start_time"]),
        )
        for r in rows
    ]


def choose(images: list[RomanImage], n: int, seed: int = 0) -> list[RomanImage]:
    """Pick n images spread across programs: round-robin over programs, random within each.

    New data arrives in large batches from a few programs, so taking the newest n would
    usually mean n detectors of the same exposure.
    """
    rng = np.random.default_rng(seed)
    by_program: dict[str, list[RomanImage]] = defaultdict(list)
    for im in sorted(images, key=lambda im: im.name):
        by_program[im.program].append(im)
    queues = {p: [ims[i] for i in rng.permutation(len(ims))] for p, ims in by_program.items()}
    out: list[RomanImage] = []
    while len(out) < n and any(queues.values()):
        for p in sorted(queues):
            if queues[p] and len(out) < n:
                out.append(queues[p].pop())
    return out
