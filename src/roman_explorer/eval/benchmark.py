"""Build fixed injection benchmarks from the val or test sky region.

A benchmark holds:
- ``normal``: clean galaxies and stars (not near bright sources),
- anomalies (merger, point_on_galaxy, arc) injected into galaxy hosts,
- artefacts (cosmic_ray, trail, hot_column) injected into clean cutouts,
- ``spike``: real diffraction-spike fragments (natural artefacts, not injected).

All donors, PSF templates and hosts come from the same split, so nothing from the training
sky region leaks into evaluation.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from roman_explorer.data.dataset import SPIKE_DIST, CutoutStore
from roman_explorer.synth import inject

AMP_RANGE = {"anomaly": (2.0, 50.0), "artefact": (3.0, 100.0)}


def _pick(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(pool) == 0:
        raise ValueError("empty pool")
    return pool["gid"].to_numpy()[rng.choice(len(pool), n, replace=len(pool) < n)]


def build_benchmark(
    store: CutoutStore,
    split: pd.Series,
    which: str,
    n_normal: int = 4000,
    n_per_type: int = 400,
    seed: int = 0,
) -> tuple[np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = store.index[split.to_numpy() == which]
    clean = idx[(idx["kind"].isin(["galaxy", "star"])) & (idx["bright_dist"] >= SPIKE_DIST)]
    galaxies = clean[clean["kind"] == "galaxy"]
    hosts = galaxies[(galaxies["snr"] >= 20) & (galaxies["snr"] <= 500)]
    donors = galaxies[(galaxies["snr"] >= 30) & (galaxies["snr"] <= 1000)]
    stars = clean[(clean["kind"] == "star") & (clean["snr"] >= 200) & (clean["snr"] <= 2000)]
    spikes = idx[idx["kind"] == "spike"]

    normal_gids = _pick(clean, min(n_normal, len(clean)), rng)
    stamps: list[np.ndarray] = [store.stamps(normal_gids)]
    meta: list[pd.DataFrame] = [
        pd.DataFrame({"label": "normal", "group": "normal", "strength": np.nan, "gid": normal_gids})
    ]

    def add(label: str, group: str, host_pool: pd.DataFrame, fn: Callable) -> None:
        gids = _pick(host_pool, n_per_type, rng)
        amps = inject.log_uniform(rng, *AMP_RANGE[group], n_per_type)
        base = store.stamps(gids)
        out = np.stack([fn(base[i], float(amps[i])) for i in range(n_per_type)])
        stamps.append(out)
        meta.append(pd.DataFrame({"label": label, "group": group, "strength": amps, "gid": gids}))

    donor_st = store.stamps(_pick(donors, n_per_type, rng))
    psf_st = store.stamps(_pick(stars, n_per_type, rng))
    counter = {"merger": 0, "point_on_galaxy": 0}

    def merger_fn(h: np.ndarray, a: float) -> np.ndarray:
        i = counter["merger"]
        counter["merger"] += 1
        return inject.merger(h, donor_st[i], rng, a)

    def pog_fn(h: np.ndarray, a: float) -> np.ndarray:
        i = counter["point_on_galaxy"]
        counter["point_on_galaxy"] += 1
        return inject.point_on_galaxy(h, psf_st[i], rng, a)

    add("merger", "anomaly", hosts, merger_fn)
    add("point_on_galaxy", "anomaly", hosts, pog_fn)
    add("arc", "anomaly", hosts, lambda h, a: inject.arc(h, rng, a))
    add("cosmic_ray", "artefact", clean, lambda h, a: inject.cosmic_ray(h, rng, a))
    add("trail", "artefact", clean, lambda h, a: inject.trail(h, rng, a))
    add("hot_column", "artefact", clean, lambda h, a: inject.hot_column(h, rng, a))

    if len(spikes):
        sg = _pick(spikes, min(n_per_type, len(spikes)), rng)
        stamps.append(store.stamps(sg))
        meta.append(
            pd.DataFrame({"label": "spike", "group": "artefact", "strength": np.nan, "gid": sg})
        )

    x = np.concatenate(stamps).astype(np.float32)
    m = pd.concat(meta, ignore_index=True)
    m["split"] = which
    return x, m


def save_benchmark(out_dir: Path, which: str, x: np.ndarray, meta: pd.DataFrame) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{which}.npy", x.astype(np.float16))
    meta.to_parquet(out_dir / f"{which}.parquet", index=False)


def load_benchmark(out_dir: Path, which: str) -> tuple[np.ndarray, pd.DataFrame]:
    x = np.load(out_dir / f"{which}.npy").astype(np.float32)
    return x, pd.read_parquet(out_dir / f"{which}.parquet")
