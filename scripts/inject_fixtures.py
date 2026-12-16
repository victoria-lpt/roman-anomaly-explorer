"""Write web/tests/inject-fixtures.json: Python injections with fixed random draws.

The web tests replay the same draws through the TypeScript port and compare the stamps.
Run again after changing synth/inject.py:  uv run python scripts/inject_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from roman_explorer.synth import inject

OUT = Path(__file__).resolve().parents[1] / "web" / "tests" / "inject-fixtures.json"


class FixedDraws:
    """Generator stand-in: every draw consumes the next unit value u in [0, 1)."""

    def __init__(self, units: list[float]):
        self.units, self.i = units, 0

    def _u(self) -> float:
        u = self.units[self.i % len(self.units)]
        self.i += 1
        return u

    def uniform(self, lo, hi, size=None):
        if size is None:
            return lo + self._u() * (hi - lo)
        return np.array([lo + self._u() * (hi - lo) for _ in range(size)])

    def integers(self, lo, hi):
        return lo + int(self._u() * (hi - lo))

    def random(self):
        return self._u()

    def choice(self, a, size=None):
        a = np.asarray(a)
        if size is None:
            return a[int(self._u() * len(a))]
        return np.array([a[int(self._u() * len(a))] for _ in range(size)])


def blob(rng: np.random.Generator, cy: float, cx: float, peak: float, sigma: float) -> np.ndarray:
    yy, xx = np.mgrid[:64, :64]
    g = peak * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / sigma**2)
    return np.round(g + rng.normal(0, 1, (64, 64)), 4).astype(np.float64)


def main() -> None:
    rng = np.random.default_rng(0)
    host = blob(rng, 32, 31, 40, 3.0)
    donor = blob(rng, 33, 32, 60, 2.5)
    psf = blob(rng, 32, 32, 300, 1.0)
    units = np.round(rng.uniform(0, 1, 64), 6).tolist()
    cases = {
        "arc": lambda r: inject.arc(host, r, 12.0),
        "merger": lambda r: inject.merger(host, donor, r, 8.0),
        "point_on_galaxy": lambda r: inject.point_on_galaxy(host, psf, r, 20.0),
        "trail": lambda r: inject.trail(host, r, 10.0),
        "cosmic_ray": lambda r: inject.cosmic_ray(host, r, 30.0),
        "hot_column": lambda r: inject.hot_column(host, r, 6.0),
    }
    out = {
        "host": host.ravel().tolist(),
        "donor": donor.ravel().tolist(),
        "psf": psf.ravel().tolist(),
        "units": units,
        "mask": np.round(inject.source_mask(donor), 6).ravel().tolist(),
        "cases": {k: np.round(f(FixedDraws(units)), 5).ravel().tolist() for k, f in cases.items()},
    }
    OUT.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
