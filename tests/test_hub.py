import json

import numpy as np
import pandas as pd
import pytest
from test_api import toy_app_config

from roman_explorer import hub
from roman_explorer.catalog import CatalogPaths


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    root = tmp_path_factory.mktemp("hub")
    cfg = toy_app_config(root)
    # pack_models expects the usual layout: <data>/catalog/<name>, artifacts/encoder/<model>
    head_dir = root / "artifacts" / "artefact_head" / "toy_head"
    head_dir.mkdir(parents=True)
    cfg.head_ckpt.rename(head_dir / "head.pt")
    return cfg, root


def test_reference_carries_bank_and_threshold(toy, tmp_path):
    cfg, _ = toy
    info = hub.pack_reference(cfg.catalog_dir, tmp_path / "reference")
    full = CatalogPaths(cfg.catalog_dir)
    ref = CatalogPaths(tmp_path / "reference")
    bank = np.load(full.bank)
    assert np.array_equal(np.load(ref.embeddings), np.load(full.embeddings)[bank])
    assert np.array_equal(np.load(ref.bank), np.arange(len(bank)))
    kinds = pd.read_parquet(ref.table)["kind"].to_numpy()
    assert np.array_equal(kinds, pd.read_parquet(full.table)["kind"].to_numpy()[bank])
    cat = pd.read_parquet(full.table)
    want = np.percentile(cat.loc[cat["split"] != "train", "anomaly_score"], hub.DOMAIN_PCT)
    assert info["domain_threshold"] == pytest.approx(want, abs=1e-6)
    assert json.loads(ref.meta.read_text())["model"] == "toy"


def test_pack_models_layout(toy, tmp_path):
    cfg, root = toy
    out = tmp_path / "pack"
    summary = hub.pack_models(cfg.catalog_dir, root / "artifacts", out, onnx=False)
    assert (out / "encoder" / "toy" / "encoder.pt").exists()
    assert (out / "encoder" / "toy_head" / "encoder.pt").exists()
    assert (out / "artefact_head" / "toy_head" / "head.pt").exists()
    assert (out / "reference" / "meta.json").exists()
    assert summary["models"] == ["toy", "toy_head"]


def test_default_sim_catalog(tmp_path):
    assert hub.default_sim_catalog(tmp_path) == "reference"
    (tmp_path / "catalog" / "final").mkdir(parents=True)
    (tmp_path / "catalog" / "final" / "meta.json").write_text("{}")
    assert hub.default_sim_catalog(tmp_path) == "final"


def test_download_models_places_and_skips(tmp_path, monkeypatch):
    files = {
        "README.md": b"card",
        "encoder/m/encoder.pt": b"weights",
        "reference/meta.json": b"{}",
        "onnx/anomaly.onnx": b"onnx",
    }
    monkeypatch.setattr(hub, "_list_files", lambda repo: [(k, len(v)) for k, v in files.items()])
    calls = []

    def fake_stream(url, progress=None):
        calls.append(url)
        yield files[url.split("/resolve/main/")[1]]

    monkeypatch.setattr("roman_explorer.ingest.openuniverse._stream", fake_stream)
    got = hub.download_models(tmp_path / "artifacts", tmp_path / "catalog", max_mbps=None)
    assert sorted(got) == ["encoder/m/encoder.pt", "reference/meta.json"]
    assert (tmp_path / "artifacts" / "encoder" / "m" / "encoder.pt").read_bytes() == b"weights"
    assert (tmp_path / "catalog" / "reference" / "meta.json").read_bytes() == b"{}"
    # a second run downloads nothing
    assert hub.download_models(tmp_path / "artifacts", tmp_path / "catalog", max_mbps=None) == []
    assert len(calls) == 2
