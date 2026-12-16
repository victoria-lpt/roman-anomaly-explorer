"""Stream simulated exposures -> detect -> cut out -> write shards, within a disk cap."""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import astropy.units as u
import numpy as np
from astropy.wcs import WCS
from astropy_healpix import HEALPix

from roman_explorer.config import Config
from roman_explorer.ingest.openuniverse import (
    ExposureRef,
    MissingInArchive,
    fetch_exposure,
    list_pointings,
    sample_exposures,
    set_rate_limit,
)
from roman_explorer.process.cutouts import (
    dir_size_bytes,
    extract,
    in_bounds,
    shard_exists,
    write_shard,
)
from roman_explorer.process.detect import detect, match_truth

log = logging.getLogger(__name__)


@dataclass
class ShardResult:
    exposure_id: str
    n_detected: int
    n_cutouts: int
    seconds: float
    skipped: bool = False


def process_exposure(ref: ExposureRef, cfg: Config, seed: int = 0) -> ShardResult:
    if shard_exists(cfg.cutout_dir, ref.exposure_id):
        return ShardResult(ref.exposure_id, 0, 0, 0.0, skipped=True)
    t0 = time.perf_counter()
    exp = fetch_exposure(ref, cfg.source)
    det = detect(exp.sci, cfg.detection)
    shape = exp.sci.shape
    del exp.sci  # free ~64 MB early

    src = det.sources[in_bounds(det.sources, shape, cfg.cutouts.size, cfg.detection.edge_margin)]
    src = src.reset_index(drop=True)
    if len(src) > cfg.cutouts.max_per_exposure:
        rng = np.random.default_rng(seed + ref.pointing * 100 + ref.sca)
        keep = np.sort(rng.choice(len(src), cfg.cutouts.max_per_exposure, replace=False))
        src = src.iloc[keep].reset_index(drop=True)
    src = match_truth(src, exp.truth, shape, cfg.detection.truth_match_radius)

    ra, dec = WCS(exp.header).all_pix2world(src["x"], src["y"], 0)
    hp = HEALPix(nside=cfg.splits.healpix_nside, order="nested")
    src["ra"], src["dec"] = ra, dec
    src["healpix"] = hp.lonlat_to_healpix(ra * u.deg, dec * u.deg)
    src["exposure_id"] = ref.exposure_id
    src["filter"] = ref.filter
    src["pointing"] = ref.pointing
    src["sca"] = ref.sca
    src["mjd"] = float(exp.header["MJD-OBS"])
    src["row"] = np.arange(len(src))

    stamps = extract(det.image, det.rms, src["x"].to_numpy(), src["y"].to_numpy(), cfg.cutouts.size)
    write_shard(cfg.cutout_dir, ref.exposure_id, stamps, src)
    return ShardResult(ref.exposure_id, len(det.sources), len(src), time.perf_counter() - t0)


def _init_worker(bytes_per_s: float | None) -> None:
    """Low CPU priority and a per-worker share of the download bandwidth cap."""
    os.nice(10)
    set_rate_limit(bytes_per_s)


def run_ingest(
    cfg: Config,
    n_exposures: int,
    workers: int = 2,
    seed: int = 0,
    max_mbps: float | None = None,
) -> list[ShardResult]:
    cap = cfg.disk_cap_gb * 1e9
    used = dir_size_bytes(cfg.data_path)
    if used >= cap:
        log.warning("Disk cap reached (%.2f GB); nothing to do", used / 1e9)
        return []
    pointings = list_pointings(cfg.source)
    refs = sample_exposures(pointings, n_exposures, cfg.source.filter, seed)
    log.info(
        "%d pointings available; processing %d exposures (bandwidth cap: %s)",
        len(pointings),
        len(refs),
        f"{max_mbps} Mbit/s" if max_mbps else "none",
    )

    results: list[ShardResult] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(max_mbps * 1e6 / 8 / workers if max_mbps else None,),
    ) as pool:
        futures = {pool.submit(process_exposure, r, cfg, seed): r for r in refs}
        for fut in as_completed(futures):
            ref = futures[fut]
            try:
                res = fut.result()
            except MissingInArchive as e:
                log.warning("%s: not in archive, skipped (%s)", ref.exposure_id, e)
                continue
            except Exception:
                log.exception("Failed %s", ref.exposure_id)
                continue
            results.append(res)
            used = dir_size_bytes(cfg.data_path)
            log.info(
                "%s: %s %d cutouts (%d detected) in %.0fs; disk %.2f/%.1f GB",
                res.exposure_id,
                "skipped" if res.skipped else "wrote",
                res.n_cutouts,
                res.n_detected,
                res.seconds,
                used / 1e9,
                cfg.disk_cap_gb,
            )
            if used >= cap:
                log.warning("Disk cap reached; cancelling remaining exposures")
                for f in futures:
                    f.cancel()
                break
    return results
