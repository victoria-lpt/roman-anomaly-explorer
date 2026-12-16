import json
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from test_api import _make_shards

from roman_explorer.api.app import AppConfig, create_app
from roman_explorer.catalog import build_catalog
from roman_explorer.config import load_config
from roman_explorer.data.dataset import CutoutStore
from roman_explorer.models.encoder import Encoder
from roman_explorer.monitor import run as monitor_run
from roman_explorer.monitor.catalog import build_real_catalog, predict_kind
from roman_explorer.monitor.mast import RomanImage, choose
from roman_explorer.monitor.reader import read_cal
from roman_explorer.monitor.run import MonitorState, process_image, real_cutout_dir, run_monitor
from roman_explorer.process.cutouts import write_shard


def _img(name, program="1006"):
    return RomanImage(name, program, "WFI01", "2026-12-15T10:00:00", "2026-11-01T00:00:00")


def test_choose_spreads_over_programs():
    ims = [_img(f"a{i}", "1006") for i in range(10)] + [_img(f"b{i}", "1009") for i in range(2)]
    picked = choose(ims, 4, seed=1)
    assert len(picked) == 4 and len({p.name for p in picked}) == 4
    assert sum(p.program == "1009" for p in picked) == 2
    assert choose(ims, 4, seed=1) == picked
    assert len(choose(ims, 50)) == 12


def test_cal_url():
    url = _img("r0100601001001005001_0001_wfi01_f158").cal_url
    assert unquote(url).endswith(
        "r0100601001001005001_0001_wfi01_f158/r0100601001001005001_0001_wfi01_f158_cal.asdf"
    )


@pytest.fixture
def fake_cal(tmp_path):
    """A small fake Roman L2 image with a few bright sources and a band of bad columns."""
    import roman_datamodels.datamodels as dm
    from roman_datamodels.dqflags import pixel

    m = dm.ImageModel.create_fake_data(shape=(512, 512))
    rng = np.random.default_rng(0)
    data = rng.normal(0.5, 0.01, (512, 512)).astype(np.float32)
    yy, xx = np.mgrid[:512, :512]
    for x, y in [(100, 120), (300, 250), (420, 400), (200, 380)]:
        data += 2.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0**2))
    dq = np.zeros((512, 512), np.uint32)
    dq[:, 298:304] = pixel.DO_NOT_USE  # bad band through the second source (~9% of a stamp)
    data[:, 298:304] = 1e4
    m.data, m.dq = data, dq
    m.meta.instrument.optical_element = "F158"
    path = tmp_path / "x_cal.asdf"
    m.save(path)
    return path


def test_read_and_process_real_image(fake_cal, tmp_path):
    real = read_cal(fake_cal)
    assert real.sci.shape == (512, 512) and real.bad[:, 300].all() and real.filter == "F158"
    cfg = load_config()
    out = tmp_path / "cutouts"
    n = process_image(_img("fake"), real, cfg, out, run_id=1, ingested_at="2026-12-16T10:00:00")
    # the source on the bad band is dropped; the band itself is not detected
    assert n == 3
    idx = pd.read_parquet(out / "run00001_fake.parquet")
    assert np.isfinite(idx[["ra", "dec"]].to_numpy()).all()
    assert (idx["run_id"] == 1).all() and (idx["truth_type"] == "none").all()
    stamps = np.load(out / "run00001_fake.npy")
    assert stamps.shape == (3, 64, 64) and stamps[:, 32, 32].min() > 20  # sources in sigma units


def test_run_monitor_bookkeeping(tmp_path, monkeypatch):
    cfg = load_config().model_copy(update={"data_dir": tmp_path})
    ims = [_img(f"r{i}", "1006" if i % 2 else "1009") for i in range(5)]
    monkeypatch.setattr(monitor_run, "query_new", lambda since, optical_element: ims)
    fetched = []

    def fake_download(im, cfg, run_id, ingested_at, seed=0):
        fetched.append(im.name)
        return 10

    monkeypatch.setattr(monitor_run, "download_and_process", fake_download)

    dry = run_monitor(cfg, n_images=2, dry_run=True)
    assert dry["new"] == 5 and len(dry["chosen"]) == 2 and not fetched
    assert not MonitorState.path(cfg).exists()

    first = run_monitor(cfg, n_images=2, max_mbps=None)
    second = run_monitor(cfg, n_images=10, max_mbps=None)
    assert first["cutouts"] == 20 and second["new"] == 3 and len(second["processed"]) == 3
    assert len(set(fetched)) == 5
    state = json.loads(MonitorState.path(cfg).read_text())
    assert [r["run_id"] for r in state["runs"]] == [1, 2]
    assert state["watermark"] == "2026-12-15"


def test_predict_kind_majority():
    sim = np.eye(4, dtype=np.float32)[[0, 0, 0, 1, 1, 1]]
    kinds = np.array(["galaxy"] * 3 + ["star"] * 3)
    q = np.eye(4, dtype=np.float32)[[0, 1]]
    assert list(predict_kind(q, sim, kinds, k=3)) == ["galaxy", "star"]


def test_real_catalog_served_with_new_flags(tmp_path):
    torch.manual_seed(0)
    sim_cut = tmp_path / "sim"
    _make_shards(sim_cut)
    store = CutoutStore(sim_cut)
    split = pd.Series(np.where(store.index["healpix"] == 0, "train", "test"))
    encoder = Encoder().eval()
    enc_dir = tmp_path / "artifacts" / "encoder" / "toy"
    enc_dir.mkdir(parents=True)
    torch.save({"encoder": encoder.state_dict(), "epoch": 0, "config": {}}, enc_dir / "encoder.pt")
    sim_dir = tmp_path / "catalog" / "toy"
    build_catalog(store, split, encoder, sim_dir, model_name="toy", n_bank=50, n_map=100)

    # two "runs" of real cutouts: reuse simulated stamps, drop truth
    real_cut = tmp_path / "real"
    for run_id, s in [(1, 0), (2, 1)]:
        idx = store.index[store.index["exposure_id"] == f"H158_{s}_1"].copy()
        stamps = store.stamps(idx["gid"].to_numpy()).astype(np.float16)
        idx = idx.drop(columns=["gid", "shard", "kind"]).assign(
            truth_type="none",
            program="1006",
            detector="WFI01",
            start_time="2026-11-01",
            filedate="2026-12-15",
            run_id=run_id,
            ingested_at=f"2026-12-1{run_id}T00:00:00",
        )
        write_shard(real_cut, f"real_{s}", stamps, idx)

    out = tmp_path / "catalog" / "real"
    cat = build_real_catalog(CutoutStore(real_cut), sim_dir, out, encoder, cutout_dir=real_cut)
    assert len(cat) == 120 and set(cat["kind"]) <= {"galaxy", "star"}
    meta = json.loads((out / "meta.json").read_text())
    assert meta["source"] == "real" and meta["bank"] == "simulated" and meta["last_run"] == 2
    assert meta["artefact_labels"] is False and 0 <= meta["domain"]["in_domain_share"] <= 1
    assert "sim_distance" in cat and cat["in_domain"].dtype == bool

    client = TestClient(
        create_app(
            AppConfig(
                catalog_dir=out,
                cutout_dir=real_cut,
                encoder_ckpt=enc_dir / "encoder.pt",
                head_ckpt=None,
                artifacts_dir=tmp_path / "artifacts",
                feedback_db=tmp_path / "fb.sqlite",
            )
        )
    )
    ov = client.get("/api/overview").json()
    assert ov["source"] == "real"
    assert ov["last_run"] == {
        "run_id": 2,
        "at": "2026-12-12T00:00:00",
        "n_objects": 60,
        "n_images": 1,
        "n_runs": 2,
        "in_domain_share": ov["last_run"]["in_domain_share"],
    }
    assert [r["run_id"] for r in ov["domain_by_run"]] == [1, 2]
    assert client.get("/api/objects/3").json()["in_domain"] in (True, False)
    new = client.get("/api/anomalies", params={"new_only": True, "hide_artefacts": False}).json()
    assert new["total"] == 60 and all(it["is_new"] for it in new["items"])
    tried = client.post("/api/try", json={"gid": 3, "injection": "arc", "strength": 50}).json()
    assert 0 <= tried["anomaly_pct"] <= 100


def test_real_cutout_dir_is_under_data(tmp_path):
    cfg = load_config().model_copy(update={"data_dir": tmp_path})
    assert real_cutout_dir(cfg).is_relative_to(tmp_path)


def test_inpaint_fills_holes():
    from roman_explorer.process.detect import inpaint

    img = np.ones((40, 40), np.float32) * 5
    bad = np.zeros_like(img, bool)
    bad[10:20, 10:13] = True
    img[bad] = 1e4
    out = inpaint(img, bad)
    assert np.allclose(out, 5)
