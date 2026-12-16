"""One monitor run: find new Roman images in MAST, cut a few of them up, rescore.

Each run downloads at most ``n_images`` calibrated detector images (~200 MB each), one at a
time, bandwidth-capped. The image is deleted as soon as its cutouts are written. A small JSON
state file remembers what was already processed and when the last run happened.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy_healpix import HEALPix

from roman_explorer.config import Config
from roman_explorer.ingest.openuniverse import _stream, set_rate_limit
from roman_explorer.monitor.mast import RomanImage, choose, query_new
from roman_explorer.monitor.reader import RealImage, read_cal
from roman_explorer.process.cutouts import dir_size_bytes, extract, in_bounds, write_shard
from roman_explorer.process.detect import detect

log = logging.getLogger(__name__)

FILTER = "F158"  # Roman's name for the band the simulated training data uses (H158)
MAX_BAD_FRACTION = 0.05  # drop cutouts with more unusable pixels than this
FIRST_RUN_LOOKBACK_DAYS = 7


def shard_name(run_id: int, image: str) -> str:
    """Shards sort by name, so the run prefix keeps object ids stable as runs are added."""
    return f"run{run_id:05d}_{image}"


def real_dir(cfg: Config) -> Path:
    return cfg.data_path / "real"


def real_cutout_dir(cfg: Config) -> Path:
    return real_dir(cfg) / "cutouts" / FILTER


@dataclass
class MonitorState:
    watermark: str | None = None  # newest MAST file date seen so far
    processed: list[str] = field(default_factory=list)
    runs: list[dict] = field(default_factory=list)

    @staticmethod
    def path(cfg: Config) -> Path:
        return real_dir(cfg) / "monitor_state.json"

    @classmethod
    def load(cls, cfg: Config) -> MonitorState:
        p = cls.path(cfg)
        return cls(**json.loads(p.read_text())) if p.exists() else cls()

    def save(self, cfg: Config) -> None:
        p = self.path(cfg)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2))
        tmp.replace(p)


def process_image(
    im: RomanImage,
    real: RealImage,
    cfg: Config,
    out_dir: Path,
    run_id: int,
    ingested_at: str,
    seed: int = 0,
) -> int:
    """Detect sources in one real image and write its cutouts as a shard. Returns the count."""
    det = detect(real.sci, cfg.detection, bad=real.bad)
    shape = real.sci.shape
    size = cfg.cutouts.size
    src = det.sources[in_bounds(det.sources, shape, size, cfg.detection.edge_margin)]
    src = src.reset_index(drop=True)
    if len(src) > cfg.cutouts.max_per_exposure:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(src), cfg.cutouts.max_per_exposure, replace=False)
        src = src.iloc[np.sort(keep)].reset_index(drop=True)

    xs, ys = src["x"].to_numpy(), src["y"].to_numpy()
    bad_frac = extract(real.bad.astype(np.float32), np.ones_like(det.rms), xs, ys, size)
    ok = bad_frac.astype(np.float32).mean(axis=(1, 2)) <= MAX_BAD_FRACTION
    src = src[ok].reset_index(drop=True)
    if src.empty:
        return 0

    ra, dec = real.pix2sky(src["x"].to_numpy(), src["y"].to_numpy())
    hp = HEALPix(nside=cfg.splits.healpix_nside, order="nested")
    src["ra"], src["dec"] = ra, dec
    src["healpix"] = hp.lonlat_to_healpix(ra * u.deg, dec * u.deg)
    src["truth_type"] = "none"  # real data has no truth; kind is predicted later
    src["exposure_id"] = im.name
    src["filter"] = real.filter
    src["program"] = im.program
    src["detector"] = im.detector
    src["start_time"] = im.start_time
    src["filedate"] = im.filedate
    src["run_id"] = run_id
    src["ingested_at"] = ingested_at
    src["row"] = np.arange(len(src))

    stamps = extract(det.image, det.rms, src["x"].to_numpy(), src["y"].to_numpy(), size)
    write_shard(out_dir, shard_name(run_id, im.name), stamps, src)
    return len(src)


def download_and_process(
    im: RomanImage, cfg: Config, run_id: int, ingested_at: str, seed: int = 0
) -> int:
    with tempfile.NamedTemporaryFile(suffix="_cal.asdf") as tmp:
        for chunk in _stream(im.cal_url):
            tmp.write(chunk)
        tmp.flush()
        real = read_cal(Path(tmp.name))
    return process_image(im, real, cfg, real_cutout_dir(cfg), run_id, ingested_at, seed)


def run_monitor(
    cfg: Config,
    n_images: int = 3,
    max_mbps: float | None = 4.0,
    since: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Poll MAST, process up to n_images new images, and return a summary of the run."""
    state = MonitorState.load(cfg)
    now = datetime.now(UTC)
    if since is None:
        first = (now - timedelta(days=FIRST_RUN_LOOKBACK_DAYS)).date().isoformat()
        since = state.watermark or first
    available = query_new(since, optical_element=FILTER)
    done = set(state.processed)
    new = [im for im in available if im.name not in done]
    run_id = len(state.runs) + 1
    chosen = choose(new, n_images, seed=run_id)
    summary: dict = {
        "run_id": run_id,
        "at": now.isoformat(timespec="seconds"),
        "since": since,
        "available": len(available),
        "new": len(new),
        "chosen": [im.name for im in chosen],
    }
    log.info(
        "MAST: %d images since %s, %d new; processing %d",
        len(available),
        since,
        len(new),
        len(chosen),
    )
    if dry_run or not chosen:
        return summary | {"processed": [], "cutouts": 0}

    if dir_size_bytes(cfg.data_path) >= cfg.disk_cap_gb * 1e9:
        log.warning("Disk cap reached; not downloading")
        return summary | {"processed": [], "cutouts": 0}

    set_rate_limit(max_mbps * 1e6 / 8 if max_mbps else None)
    processed, n_cut = [], 0
    for im in chosen:
        t0 = time.perf_counter()
        try:
            n = download_and_process(im, cfg, run_id, summary["at"], seed=run_id)
        except Exception:  # one bad file should not end the run
            log.exception("failed on %s", im.name)
            continue
        processed.append(im.name)
        n_cut += n
        state.processed.append(im.name)
        log.info("%s: %d cutouts in %.0fs", im.name, n, time.perf_counter() - t0)

    if available:
        state.watermark = max(im.filedate for im in available)[:10]
    summary |= {"processed": processed, "cutouts": n_cut}
    state.runs.append(summary)
    state.save(cfg)
    return summary
