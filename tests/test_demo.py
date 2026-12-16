import json

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from test_api import toy_app_config

from roman_explorer.api.app import create_app
from roman_explorer.catalog import load_head
from roman_explorer.data.dataset import CutoutStore
from roman_explorer.demo.snapshot import TOP_PCT, export_demo, select_objects
from roman_explorer.models.encoder import Encoder
from roman_explorer.train.ssl import embed, load_encoder

pytest.importorskip("onnxruntime")
from roman_explorer.demo import onnx_models  # noqa: E402


def test_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    enc = Encoder().eval()
    stamps = np.random.default_rng(0).normal(0, 5, (4, 64, 64)).astype(np.float32)
    path = onnx_models.export(onnx_models.AnomalyNet(enc), tmp_path / "a.onnx", "embedding")
    # the graph includes the asinh stretch, so it must match embed() on raw stamps
    assert np.abs(onnx_models.run_onnx(path, stamps) - embed(enc, stamps)).max() < 1e-4


def test_select_objects_keeps_top_and_samples_mapped():
    rng = np.random.default_rng(0)
    cat = pd.DataFrame(
        {
            "gid": np.arange(200),
            "anomaly_pct": np.linspace(0, 100, 200),
            "map_x": np.where(np.arange(200) % 2 == 0, 1.0, np.nan),
        }
    )
    sel = select_objects(cat, 60, always=[1], seed=int(rng.integers(100)))
    assert len(sel) == 60 and np.all(np.diff(sel) > 0)
    assert set(cat.loc[cat["anomaly_pct"] >= TOP_PCT, "gid"]) <= set(sel) and 1 in sel
    sampled = set(sel) - set(cat.loc[cat["anomaly_pct"] >= TOP_PCT, "gid"]) - {1}
    assert all(g % 2 == 0 for g in sampled)  # only objects on the map are sampled


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    cfg = toy_app_config(root)
    out = root / "demo-data"
    summary = export_demo(cfg, out, n_objects=60)
    return cfg, out, summary


def test_snapshot_files(snapshot):
    cfg, out, summary = snapshot
    meta = json.loads((out / "meta.json").read_text())
    objects = json.loads((out / "objects.json").read_text())
    n = len(objects["gid"])
    assert n == meta["n_objects"] == summary["objects"] >= 60
    assert all(np.diff(objects["gid"]) > 0)
    assert json.loads((out / "overview.json").read_text())["demo"]["n_objects"] == n
    assert summary["onnx_max_abs_diff"]["anomaly"] < 1e-4
    assert summary["onnx_max_abs_diff"]["artefact"] < 1e-4

    # stamps are stored in object order, as float16
    first = np.frombuffer((out / "stamps" / "000.bin").read_bytes(), "<f2").reshape(-1, 64, 64)
    want = CutoutStore(cfg.cutout_dir).stamps(objects["gid"][: len(first)])
    assert np.allclose(first, want, rtol=1e-3, atol=1e-2)

    emb = np.frombuffer((out / "embeddings.bin").read_bytes(), "<f2").reshape(n, meta["dim"])
    assert np.allclose(np.linalg.norm(emb.astype(np.float32), axis=1), 1, atol=1e-2)
    scores = np.frombuffer((out / "scores.bin").read_bytes(), "<f4")
    assert np.all(np.diff(scores) >= 0)
    for pool in meta["pools"].values():
        assert set(pool) <= set(objects["gid"])


def test_snapshot_scores_match_api(snapshot):
    """Scoring a stamp the way the browser does gives the API's Try It answer."""
    cfg, out, _ = snapshot
    meta = json.loads((out / "meta.json").read_text())
    objects = json.loads((out / "objects.json").read_text())
    bank = np.frombuffer((out / "bank.bin").read_bytes(), "<f2").reshape(-1, meta["dim"])
    scores = np.frombuffer((out / "scores.bin").read_bytes(), "<f4")
    stamps = np.frombuffer((out / "stamps" / "000.bin").read_bytes(), "<f2").reshape(-1, 64, 64)
    client = TestClient(create_app(cfg))
    for i in range(0, 40, 8):
        api = client.post(
            "/api/try", json={"gid": objects["gid"][i], "injection": "none", "seed": 0}
        ).json()
        v = onnx_models.run_onnx(out / "models" / "anomaly.onnx", stamps[i : i + 1])[0]
        dist = 1 - bank.astype(np.float32) @ (v / np.linalg.norm(v))
        score = np.sort(dist)[: meta["k"]].mean()
        pct = np.searchsorted(scores, score) / len(scores) * 100
        assert abs(score - api["anomaly_score"]) < 2e-3
        assert abs(pct - api["anomaly_pct"]) < 2.0

        head_enc = load_encoder(cfg.head_encoder_ckpt)
        net = onnx_models.ArtefactNet(head_enc, load_head(cfg.head_ckpt, head_enc.dim))
        with torch.no_grad():
            p = net(torch.as_tensor(stamps[i : i + 1].astype(np.float32))).numpy()[0]
        got = onnx_models.run_onnx(out / "models" / "artefact.onnx", stamps[i : i + 1])[0]
        assert np.abs(got - p).max() < 1e-4
