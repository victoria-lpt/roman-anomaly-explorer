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
    prev = tmp_path / "previews"
    n = process_image(
        _img("fake"), real, cfg, out, run_id=1, ingested_at="2026-12-16T10:00:00", previews=prev
    )
    meta = json.loads((prev / "fake.json").read_text())
    assert meta["src_shape"] == [512, 512] and meta["source"] == "own"
    assert (prev / "fake.jpg").stat().st_size > 1000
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

    def fake_download(im, cfg, run_id, ingested_at, seed=0, on_bytes=None):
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


def test_check_and_fetch_buttons(tmp_path, monkeypatch):
    import time as _time

    from roman_explorer.api import monitor_jobs
    from roman_explorer.api.monitor_jobs import MonitorSettings
    from roman_explorer.monitor.run import rebuild_catalog

    torch.manual_seed(0)
    cfg = load_config().model_copy(update={"data_dir": tmp_path})
    sim_cut = tmp_path / "sim"
    _make_shards(sim_cut)
    store = CutoutStore(sim_cut)
    split = pd.Series(np.where(store.index["healpix"] == 0, "train", "test"))
    encoder = Encoder().eval()
    artifacts = tmp_path / "artifacts"
    (artifacts / "encoder" / "toy").mkdir(parents=True)
    torch.save(
        {"encoder": encoder.state_dict(), "epoch": 0, "config": {}},
        artifacts / "encoder" / "toy" / "encoder.pt",
    )
    build_catalog(
        store, split, encoder, tmp_path / "catalog" / "toy", model_name="toy", n_bank=50, n_map=100
    )

    def write_real(name, run_id, s):
        idx = store.index[store.index["exposure_id"] == f"H158_{s}_1"].copy()
        stamps = store.stamps(idx["gid"].to_numpy()).astype(np.float16)
        idx = idx.drop(columns=["gid", "shard", "kind"]).assign(
            exposure_id=name,
            truth_type="none",
            program="1006",
            detector="WFI01",
            start_time="2026-11-01",
            filedate="2026-12-15",
            run_id=run_id,
            ingested_at=f"2026-12-1{run_id}T00:00:00",
        )
        write_shard(real_cutout_dir(cfg), f"run{run_id:05d}_{name}", stamps, idx)
        return len(idx)

    first = "r0100601001001005001_0001_wfi01_f158"
    write_real(first, 1, 0)
    MonitorState(
        watermark="2026-12-15",
        processed=[first],
        runs=[{"run_id": 1, "at": "2026-12-11T00:00:00", "processed": [first], "cutouts": 60}],
    ).save(cfg)
    rebuild_catalog(cfg, "toy", artifacts)
    from roman_explorer.monitor.previews import write_preview

    write_preview(tmp_path / "previews", first, np.random.default_rng(0).normal(size=(256, 256)))

    second = "r0100901001001005001_0002_wfi07_f158"
    ims = [_img(first), _img(second, "1009")]
    monkeypatch.setattr(monitor_jobs, "query_new", lambda since, optical_element: ims)
    monkeypatch.setattr(monitor_run, "query_new", lambda since, optical_element: ims)

    def fake_download(im, cfg, run_id, ingested_at, seed=0, on_bytes=None):
        if on_bytes:
            on_bytes(100, 200)
        return write_real(im.name, run_id, 1)

    monkeypatch.setattr(monitor_run, "download_and_process", fake_download)

    out = tmp_path / "catalog" / "real"
    client = TestClient(
        create_app(
            AppConfig(
                catalog_dir=out,
                cutout_dir=real_cutout_dir(cfg),
                encoder_ckpt=artifacts / "encoder" / "toy" / "encoder.pt",
                head_ckpt=None,
                artifacts_dir=artifacts,
                feedback_db=tmp_path / "fb.sqlite",
                monitor=MonitorSettings(cfg, "toy", None, artifacts),
                preview_dir=tmp_path / "previews",
            )
        )
    )
    exps = client.get("/api/exposures").json()["items"]
    assert [e["exposure_id"] for e in exps] == [first] and exps[0]["preview"]["width"] == 256
    detail = client.get(f"/api/exposures/{first}").json()
    assert len(detail["objects"]["gid"]) == 60 and detail["program"] == "1006"
    jpg = client.get(f"/api/exposures/{first}/preview.jpg")
    assert jpg.status_code == 200 and jpg.headers["content-type"] == "image/jpeg"
    assert client.get("/api/exposures/nope/preview.jpg").status_code == 404
    assert client.get("/api/exposures/..%2F..%2Fstate/preview.jpg").status_code == 404
    assert client.get("/api/objects/3").json()["has_preview"] is True

    st = client.get("/api/monitor").json()
    assert st["enabled"] and st["job"]["state"] == "idle"
    assert st["last_download"]["images"] == [
        {"name": first, "program": "1006", "detector": "WFI01"}
    ]
    check = client.post("/api/monitor/check").json()
    assert check["available"] == 2 and check["new"] == 1

    assert client.post("/api/monitor/fetch", json={"images": 9}).status_code == 422
    assert client.post("/api/monitor/fetch", json={"images": 2}).status_code == 202
    for _ in range(300):
        job = client.get("/api/monitor").json()["job"]
        if job["state"] != "running":
            break
        _time.sleep(0.1)
    assert job["state"] == "done", job
    st = client.get("/api/monitor").json()
    assert st["last_download"]["run_id"] == 2
    assert st["last_download"]["images"][0]["program"] == "1009"
    ov = client.get("/api/overview").json()
    assert ov["n_objects"] == 120 and ov["last_run"]["run_id"] == 2
    assert client.get("/api/anomalies", params={"new_only": True}).json()["total"] == 60
