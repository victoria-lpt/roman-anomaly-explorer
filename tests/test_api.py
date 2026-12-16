import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from roman_explorer.api.app import AppConfig, collect_insights, create_app
from roman_explorer.api.feedback import FeedbackStore
from roman_explorer.api.render import normalise, render_png
from roman_explorer.catalog import build_catalog
from roman_explorer.data.dataset import CutoutStore
from roman_explorer.models.encoder import Encoder
from roman_explorer.process.cutouts import write_shard
from roman_explorer.train.artefact_head import CLASSES, train_head


def _make_shards(cutout_dir, n_shards=3, per=60, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:64, :64]
    for s in range(n_shards):
        stamps = rng.normal(0, 1, (per, 64, 64)).astype(np.float32)
        amp = rng.uniform(10, 200, per)
        width = rng.uniform(1.0, 4.0, per)
        stamps += amp[:, None, None] * np.exp(
            -((xx - 32) ** 2 + (yy - 32) ** 2)[None] / (2 * width[:, None, None] ** 2)
        )
        kinds = rng.choice(["galaxy", "star"], per)
        idx = pd.DataFrame(
            {
                "row": np.arange(per),
                "exposure_id": f"H158_{s}_1",
                "x": rng.uniform(100, 4000, per),
                "y": rng.uniform(100, 4000, per),
                "ra": rng.uniform(10, 11, per),
                "dec": rng.uniform(-45, -44, per),
                "healpix": s,
                "snr": amp * 3,
                "flux": amp * 10,
                "area": width * 10,
                "ellipticity": rng.uniform(0, 0.5, per),
                "bright_dist": 1000.0,
                "truth_type": kinds,
            }
        )
        write_shard(cutout_dir, f"H158_{s}_1", stamps.astype(np.float16), idx)


def toy_app_config(root) -> AppConfig:
    """A small scored catalog with two random-init encoders and a head, as the app uses."""
    cutouts = root / "cutouts"
    _make_shards(cutouts)
    store = CutoutStore(cutouts)
    split = pd.Series(np.where(store.index["healpix"] == 0, "train", "test"))

    torch.manual_seed(0)
    enc_dir = root / "artifacts" / "encoder" / "toy"
    enc_dir.mkdir(parents=True)
    encoder = Encoder().eval()
    torch.save({"encoder": encoder.state_dict(), "epoch": 0, "config": {}}, enc_dir / "encoder.pt")
    # the artefact head sits on a second encoder, as in the real app
    head_enc_dir = root / "artifacts" / "encoder" / "toy_head"
    head_enc_dir.mkdir(parents=True)
    head_encoder = Encoder().eval()
    torch.save(
        {"encoder": head_encoder.state_dict(), "epoch": 0, "config": {}},
        head_enc_dir / "encoder.pt",
    )

    rng = np.random.default_rng(0)
    head = train_head(
        rng.normal(0, 1, (100, encoder.dim)).astype(np.float32),
        rng.integers(0, len(CLASSES), 100),
        epochs=2,
    )
    head_path = root / "head.pt"
    torch.save(head.state_dict(), head_path)

    cat_dir = root / "catalog" / "toy"
    build_catalog(
        store,
        split,
        encoder,
        cat_dir,
        head=head,
        head_encoder=head_encoder,
        model_name="toy",
        head_model_name="toy_head",
        n_bank=50,
        n_map=100,
    )

    return AppConfig(
        catalog_dir=cat_dir,
        cutout_dir=cutouts,
        encoder_ckpt=enc_dir / "encoder.pt",
        head_ckpt=head_path,
        head_encoder_ckpt=head_enc_dir / "encoder.pt",
        artifacts_dir=root / "artifacts",
        feedback_db=root / "feedback.sqlite",
    )


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    return TestClient(create_app(toy_app_config(tmp_path_factory.mktemp("rw"))))


def test_overview(client):
    r = client.get("/api/overview").json()
    assert r["n_objects"] == 180
    assert r["n_exposures"] == 3
    assert len(r["sky"]) == 3
    assert r["model"]["model"] == "toy"
    assert len(r["top_anomalies"]) <= 12


def test_anomalies_sorted_and_paginated(client):
    r = client.get("/api/anomalies", params={"limit": 10, "hide_artefacts": False}).json()
    assert r["total"] == 180
    scores = [it["anomaly_score"] for it in r["items"]]
    assert scores == sorted(scores, reverse=True)
    page2 = client.get(
        "/api/anomalies", params={"limit": 10, "offset": 10, "hide_artefacts": False}
    ).json()
    assert {i["gid"] for i in page2["items"]}.isdisjoint({i["gid"] for i in r["items"]})


def test_object_image_and_similar(client):
    obj = client.get("/api/objects/5").json()
    assert obj["gid"] == 5 and set(obj["artefact_probs"]) == set(CLASSES)
    img = client.get("/api/objects/5/image.png", params={"stretch": "log", "size": 64})
    assert img.status_code == 200 and img.content[:8] == b"\x89PNG\r\n\x1a\n"
    sim = client.get("/api/objects/5/similar", params={"k": 5}).json()["items"]
    assert len(sim) == 5 and 5 not in [s["gid"] for s in sim]
    assert sim[0]["similarity"] >= sim[-1]["similarity"]
    assert client.get("/api/objects/9999").status_code == 404
    assert client.get("/api/objects/5/image.png", params={"stretch": "bad"}).status_code == 422


def test_feedback_roundtrip(client):
    assert client.put("/api/objects/7/feedback", json={"label": "interesting"}).status_code == 200
    assert client.get("/api/objects/7").json()["feedback"] == "interesting"
    assert client.put("/api/objects/7/feedback", json={"label": "nonsense"}).status_code == 422
    client.put("/api/objects/7/feedback", json={"label": None})
    assert client.get("/api/objects/7").json()["feedback"] is None


def test_feedback_csv(client):
    client.put("/api/objects/5/feedback", json={"label": "artefact"})
    r = client.get("/api/feedback.csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    lines = r.text.strip().splitlines()
    assert lines[0].startswith("gid,ra,dec,kind") and lines[0].endswith("label,model,updated_at")
    assert any(line.startswith("5,") and ",artefact," in line for line in lines[1:])


def test_artefact_probs_match_live_head(client):
    stored = client.get("/api/objects/3").json()["artefact_probs"]
    live = client.post("/api/try", json={"gid": 3, "injection": "none"}).json()["artefact_probs"]
    assert set(stored) == set(CLASSES)
    for c in CLASSES:
        assert abs(stored[c] - live[c]) < 1e-3


def test_map(client):
    r = client.get("/api/map").json()
    assert len(r["gid"]) == len(r["x"]) == len(r["y"]) == len(r["pct"]) > 0
    assert r["classes"] == list(CLASSES)


def test_try_it(client):
    base = client.post("/api/try", json={"gid": 3, "injection": "none"}).json()
    arc = client.post("/api/try", json={"gid": 3, "injection": "arc", "strength": 80}).json()
    assert base["image"].startswith("data:image/png;base64,")
    assert 0 <= arc["anomaly_pct"] <= 100
    assert len(arc["neighbours"]) == 8
    assert set(arc["artefact_probs"]) == set(CLASSES)
    assert client.post("/api/try", json={"injection": "laser"}).status_code == 422


def test_insights_empty_ok(client):
    r = client.get("/api/insights").json()
    assert r == {"methods": [], "artefact_heads": []}


def test_collect_insights_reads_eval_files(tmp_path):
    d = tmp_path / "baselines" / "pca_knn"
    d.mkdir(parents=True)
    (d / "test_summary.json").write_text('{"anomaly_auroc": 0.66}')
    pd.DataFrame({"label": ["arc"], "auroc": [0.7]}).to_csv(d / "test_per_type.csv", index=False)
    pd.DataFrame({"lo": [2], "hi": [4], "n": [10], "recovered": [0.1], "label": ["arc"]}).to_csv(
        d / "test_recovery.csv", index=False
    )
    r = collect_insights(tmp_path)
    assert r["methods"][0]["name"] == "pca_knn"
    assert r["methods"][0]["test"]["anomaly_auroc"] == 0.66


def test_render_stretches_bounded():
    stamp = np.random.default_rng(0).normal(0, 1, (64, 64)).astype(np.float32)
    stamp[30:34, 30:34] += 500
    for s in ("asinh", "linear", "log"):
        v = normalise(stamp, s)
        assert v.min() >= 0 and v.max() <= 1
    assert render_png(stamp, size=128)[:4] == b"\x89PNG"


def test_feedback_store_counts(tmp_path):
    fb = FeedbackStore(tmp_path / "f.sqlite")
    fb.set(1, "normal")
    fb.set(2, "normal")
    fb.set(2, "artefact")
    assert fb.counts()["normal"] == 1 and fb.counts()["artefact"] == 1
    assert fb.many([1, 2, 3]) == {1: "normal", 2: "artefact"}


def test_artefact_class_needs_confidence():
    from roman_explorer.catalog import assign_artefact_class

    proba = np.array([[0.05, 0.95, 0, 0, 0], [0.3, 0.6, 0.1, 0, 0], [0.9, 0.1, 0, 0, 0]])
    assert list(assign_artefact_class(proba)) == ["cosmic_ray", "clean", "clean"]
