"""Access to the public OpenUniverse 2024 simulated Roman Wide-Area Survey on S3.

Layout (anonymous HTTPS, no credentials):
    {prefix}/images/simple_model/{FILTER}/{pointing}/Roman_WAS_simple_model_{FILTER}_{pointing}_{sca}.fits.gz
    {prefix}/truth/{FILTER}/{pointing}/Roman_WAS_index_{FILTER}_{pointing}_{sca}.txt

Each image file is one detector (SCA 1-18), 4088x4088, with SCI/ERR/DQ extensions. Truth
files list every simulated object with 1-based detector pixel coordinates.
"""

from __future__ import annotations

import re
import tempfile
import time
import urllib.parse
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

from roman_explorer.config import SourceConfig

N_SCA = 18
TRUTH_COLUMNS = [
    "object_id",
    "ra",
    "dec",
    "x",
    "y",
    "realized_flux",
    "flux",
    "mag",
    "obj_type",
]


@dataclass(frozen=True)
class ExposureRef:
    """One detector of one simulated pointing."""

    filter: str
    pointing: int
    sca: int

    @property
    def exposure_id(self) -> str:
        return f"{self.filter}_{self.pointing}_{self.sca}"

    def image_key(self, prefix: str) -> str:
        return (
            f"{prefix}/images/simple_model/{self.filter}/{self.pointing}/"
            f"Roman_WAS_simple_model_{self.filter}_{self.pointing}_{self.sca}.fits.gz"
        )

    def truth_key(self, prefix: str) -> str:
        return (
            f"{prefix}/truth/{self.filter}/{self.pointing}/"
            f"Roman_WAS_index_{self.filter}_{self.pointing}_{self.sca}.txt"
        )


@dataclass
class Exposure:
    ref: ExposureRef
    sci: np.ndarray
    header: fits.Header
    truth: pd.DataFrame


class MissingInArchive(FileNotFoundError):
    """The archive has no such file (some pointing/SCA combinations are absent)."""


def _get(url: str, retries: int = 3, **kwargs) -> requests.Response:
    """GET with retries on network/5xx errors; 404 raises MissingInArchive immediately."""
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=120, **kwargs)
            if r.status_code == 404:
                raise MissingInArchive(url)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def list_pointings(cfg: SourceConfig) -> list[int]:
    """List all pointing ids available for the configured filter (paginated S3 listing)."""
    base = (
        f"{cfg.bucket_url}/?list-type=2&delimiter=/&prefix="
        f"{cfg.prefix}/images/simple_model/{cfg.filter}/"
    )
    pointings: list[int] = []
    token: str | None = None
    while True:
        url = base + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        xml = _get(url).text
        pointings += [int(p) for p in re.findall(r"/(\d+)/</Prefix>", xml)]
        m = re.search(r"<NextContinuationToken>([^<]+)", xml)
        if not m:
            return sorted(pointings)
        token = m.group(1)


def parse_truth(text: str) -> pd.DataFrame:
    """Parse a truth index file; converts 1-based pixel coordinates to 0-based."""
    from io import StringIO

    df = pd.read_csv(StringIO(text), sep=r"\s+", comment="#", header=None, names=TRUTH_COLUMNS)
    df["x"] -= 1.0
    df["y"] -= 1.0
    return df


_RATE_LIMIT: float | None = None  # bytes/s for this process; None = unlimited


def set_rate_limit(bytes_per_s: float | None) -> None:
    """Cap this process's download rate (set per worker so the total stays bounded)."""
    global _RATE_LIMIT
    _RATE_LIMIT = bytes_per_s if bytes_per_s and bytes_per_s > 0 else None


def _stream(url: str, progress: Callable[[int, int | None], None] | None = None) -> Iterator[bytes]:
    """Yield the body of url in chunks, sleeping as needed to respect the rate limit.

    ``progress(received_bytes, total_bytes_or_None)`` is called after each chunk.
    """
    chunk_size = 1 << 16
    start, received = time.monotonic(), 0
    with _get(url, stream=True) as r:
        length = r.headers.get("Content-Length")
        total = int(length) if length and length.isdigit() else None
        for chunk in r.iter_content(chunk_size=chunk_size):
            yield chunk
            received += len(chunk)
            if progress:
                progress(received, total)
            if _RATE_LIMIT:
                ahead = received / _RATE_LIMIT - (time.monotonic() - start)
                if ahead > 0:
                    time.sleep(ahead)


@contextmanager
def _download_to_temp(url: str) -> Iterator[Path]:
    with tempfile.NamedTemporaryFile(suffix=".fits.gz") as tmp:
        for chunk in _stream(url):
            tmp.write(chunk)
        tmp.flush()
        yield Path(tmp.name)


def fetch_exposure(ref: ExposureRef, cfg: SourceConfig) -> Exposure:
    """Stream one exposure and its truth file. Nothing is kept on disk afterwards."""
    truth_bytes = b"".join(_stream(f"{cfg.bucket_url}/{ref.truth_key(cfg.prefix)}"))
    truth = parse_truth(truth_bytes.decode())
    image_url = f"{cfg.bucket_url}/{ref.image_key(cfg.prefix)}"
    with _download_to_temp(image_url) as path, fits.open(path) as hdul:
        sci = np.asarray(hdul["SCI"].data, dtype=np.float32)
        header = hdul["SCI"].header.copy()
        header.update({k: hdul[0].header[k] for k in ("FILTER", "MJD-OBS", "EXPTIME")})
    return Exposure(ref=ref, sci=sci, header=header, truth=truth)


def sample_exposures(pointings: list[int], n: int, filter: str, seed: int = 0) -> list[ExposureRef]:
    """Pick n exposures over distinct pointings, one pseudo-random SCA each.

    Prefix-stable: the first k exposures for n > k are the same as for n == k, so growing the
    dataset reuses existing shards instead of reshuffling.
    """
    order = np.random.default_rng(seed).permutation(sorted(pointings))[:n]
    return [
        ExposureRef(
            filter, int(p), int(np.random.default_rng([seed, int(p)]).integers(1, N_SCA + 1))
        )
        for p in order
    ]
