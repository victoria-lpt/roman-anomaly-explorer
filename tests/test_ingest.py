import numpy as np
import pandas as pd
import pytest

from roman_explorer.config import DetectionConfig, load_config
from roman_explorer.ingest.openuniverse import ExposureRef, parse_truth, sample_exposures
from roman_explorer.process.cutouts import (
    extract,
    in_bounds,
    shard_exists,
    shard_paths,
    write_shard,
)
from roman_explorer.process.detect import bright_source_distance, detect, match_truth


def _gaussian_image(shape, sources, sigma_noise=10.0, bkg=80.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = bkg + rng.normal(0, sigma_noise, shape)
    for x, y, amp, width in sources:
        img += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * width**2))
    return img.astype(np.float32)


SOURCES = [(100.0, 120.0, 500.0, 1.5), (300.0, 300.0, 300.0, 2.5), (420.0, 80.0, 5e4, 1.2)]


def test_default_config_loads():
    cfg = load_config()
    assert cfg.cutouts.size == 64
    assert cfg.source.filter == "H158"


def test_exposure_keys():
    ref = ExposureRef("H158", 11740, 1)
    assert ref.exposure_id == "H158_11740_1"
    assert ref.image_key("p").endswith("H158/11740/Roman_WAS_simple_model_H158_11740_1.fits.gz")
    assert ref.truth_key("p").endswith("H158/11740/Roman_WAS_index_H158_11740_1.txt")


def test_parse_truth_converts_to_zero_based():
    text = (
        "# object_id ra dec x y realized_flux flux mag obj_type\n"
        "  1 14.1 -46.9 1.0 11.0 10.0 10.0 9.0 galaxy\n"
        "  2 14.2 -46.8 5.5 6.5 20.0 20.0 8.0 star\n"
    )
    df = parse_truth(text)
    assert df["x"].tolist() == [0.0, 4.5]
    assert df["y"].tolist() == [10.0, 5.5]
    assert df["obj_type"].tolist() == ["galaxy", "star"]


def test_sample_exposures_is_deterministic_and_distinct():
    a = sample_exposures(list(range(100)), 10, "H158", seed=1)
    b = sample_exposures(list(range(100)), 10, "H158", seed=1)
    assert a == b
    assert len({r.pointing for r in a}) == 10
    assert all(1 <= r.sca <= 18 for r in a)


def test_detect_finds_injected_sources():
    img = _gaussian_image((512, 512), SOURCES)
    det = detect(img, DetectionConfig(background_box=64))
    assert len(det.sources) >= 3
    for x, y, _, _ in SOURCES:
        d = np.hypot(det.sources.x - x, det.sources.y - y).min()
        assert d < 1.0
    # background removed and noise estimated near the true values
    assert abs(float(np.median(det.image))) < 2.0
    assert 8.0 < float(np.median(det.rms)) < 12.0


def test_bright_source_distance_excludes_self():
    src = pd.DataFrame({"x": [0.0, 10.0, 100.0], "y": [0.0, 0.0, 0.0], "snr": [5e3, 10.0, 5e3]})
    d = bright_source_distance(src)
    assert d[0] == 100.0  # nearest *other* bright source
    assert d[1] == 10.0
    assert d[2] == 100.0


def test_match_truth_prefers_brightest_and_scales_radius():
    sources = pd.DataFrame(
        {"x": [10.0, 50.0, 90.0], "y": [10.0, 50.0, 90.0], "semimajor_axis": [1.0, 6.0, 1.0]}
    )
    truth = pd.DataFrame(
        {
            "object_id": [1, 2, 3, 4],
            "x": [10.5, 11.0, 54.0, 300.0],
            "y": [10.0, 10.5, 50.0, 300.0],
            "flux": [5.0, 50.0, 10.0, 1.0],
            "obj_type": ["galaxy", "star", "galaxy", "star"],
        }
    )
    out = match_truth(sources, truth, shape=(128, 128), radius=2.0)
    assert out.loc[0, "truth_id"] == 2  # brightest within radius wins
    assert out.loc[1, "truth_id"] == 3  # 4 px away, matched via semimajor_axis radius
    assert out.loc[2, "truth_type"] == "unmatched"


def test_extract_cutouts_in_sigma_units():
    img = np.zeros((200, 200), np.float32)
    img[100, 100] = 50.0
    rms = np.full_like(img, 5.0)
    stamps = extract(img, rms, np.array([100.0]), np.array([100.0]), size=64)
    assert stamps.shape == (1, 64, 64)
    assert stamps.dtype == np.float16
    assert stamps[0, 32, 32] == pytest.approx(10.0)
    assert stamps[0].argmax() == 32 * 64 + 32


def test_in_bounds_respects_margin():
    src = pd.DataFrame({"x": [10.0, 100.0, 190.0], "y": [100.0, 100.0, 100.0]})
    assert in_bounds(src, (200, 200), size=64, margin=32).tolist() == [False, True, False]


def test_write_shard_roundtrip(tmp_path):
    stamps = np.ones((3, 64, 64), np.float16)
    idx = pd.DataFrame({"row": [0, 1, 2], "snr": [5.0, 6.0, 7.0]})
    assert not shard_exists(tmp_path, "E1")
    write_shard(tmp_path, "E1", stamps, idx)
    assert shard_exists(tmp_path, "E1")
    npy, pq = shard_paths(tmp_path, "E1")
    assert np.load(npy).shape == (3, 64, 64)
    assert pd.read_parquet(pq)["snr"].tolist() == [5.0, 6.0, 7.0]
    assert not list(tmp_path.glob("*.tmp"))


def test_get_raises_missing_without_retry(monkeypatch):
    import roman_explorer.ingest.openuniverse as ou

    calls = []

    class R:
        status_code = 404

    def fake_get(url, **kw):
        calls.append(url)
        return R()

    monkeypatch.setattr(ou.requests, "get", fake_get)
    with pytest.raises(ou.MissingInArchive):
        ou._get("https://example.invalid/x")
    assert len(calls) == 1


def test_sample_exposures_prefix_stable():
    small = sample_exposures(list(range(500)), 10, "H158", seed=3)
    big = sample_exposures(list(range(500)), 50, "H158", seed=3)
    assert big[:10] == small


def test_stream_respects_rate_limit(monkeypatch):
    import time

    import roman_explorer.ingest.openuniverse as ou

    payload = [b"x" * 65536] * 8  # 512 KiB

    class R:
        status_code = 200
        headers = {"Content-Length": str(8 * 65536)}

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            return iter(payload)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(ou.requests, "get", lambda url, **kw: R())
    ou.set_rate_limit(1_048_576)  # 1 MiB/s -> 512 KiB takes ~0.5 s
    try:
        t0 = time.monotonic()
        seen = []
        data = b"".join(
            ou._stream("https://example.invalid/x", progress=lambda g, t: seen.append((g, t)))
        )
        elapsed = time.monotonic() - t0
    finally:
        ou.set_rate_limit(None)
    assert len(data) == 8 * 65536
    assert 0.4 < elapsed < 1.5
    assert seen[-1] == (8 * 65536, 8 * 65536) and len(seen) == 8
