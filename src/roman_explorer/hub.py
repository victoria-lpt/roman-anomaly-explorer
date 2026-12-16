"""Share the trained models on the Hugging Face Hub, so nobody has to train them again.

``pack_models`` builds the folder that is uploaded to the model repo; ``download_models``
fetches it back. The folder mirrors the local layout:

    encoder/<name>/encoder.pt, config.json, eval/*      anomaly and artefact encoders
    encoder|baselines/<name>/eval files                  benchmark results (Model insights)
    artefact_head/<name>/head.pt, test.json              artefact classifier
    onnx/anomaly.onnx, onnx/artefact.onnx                for browsers and other runtimes
    reference/                                           what the monitor needs from simulation

``reference`` is a cut-down simulated catalog: the kNN bank embeddings with their kinds, and
the drift threshold computed from held-out simulated objects. It stands in for the full
``final`` catalog (150k objects) when scoring real images.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from roman_explorer.catalog import CatalogPaths

log = logging.getLogger(__name__)

HUB_REPO = "victoria-lpt/roman-anomaly-explorer"
REFERENCE = "reference"  # catalog name the reference pack is installed under
DOMAIN_PCT = 99.0
INSIGHT_FILES = (
    "test_summary.json",
    "test_per_type.csv",
    "test_recovery.csv",
    "val_summary.json",
    "val_per_type.csv",
    "val_recovery.csv",
)


def default_sim_catalog(data_path: Path) -> str:
    """The full simulated catalog if it was built here, else the downloaded reference."""
    return "final" if (data_path / "catalog" / "final" / "meta.json").exists() else REFERENCE


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def pack_reference(sim_dir: Path, out: Path) -> dict:
    """Bank embeddings, their kinds, and the drift threshold from a full simulated catalog."""
    sim = CatalogPaths(sim_dir)
    meta = json.loads(sim.meta.read_text())
    cat = pd.read_parquet(sim.table, columns=["kind", "split", "anomaly_score"])
    bank = np.load(sim.bank)
    emb = np.load(sim.embeddings, mmap_mode="r")
    held_out = cat.loc[cat["split"] != "train", "anomaly_score"].to_numpy()
    threshold = float(np.percentile(held_out, DOMAIN_PCT))

    ref = CatalogPaths(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(ref.embeddings, np.asarray(emb[bank], dtype=np.float16))
    np.save(ref.bank, np.arange(len(bank)))
    cat.iloc[bank].reset_index(drop=True).to_parquet(ref.table, index=False)
    info = {
        "model": meta["model"],
        "head_model": meta.get("head_model"),
        "source": "simulated",
        "reference": True,
        "from_catalog": sim_dir.name,
        "n_objects": len(bank),
        "n_bank": len(bank),
        "k": meta.get("k", 10),
        "embedding_dim": meta.get("embedding_dim", int(emb.shape[1])),
        "domain_threshold": round(threshold, 6),
        "domain_percentile": DOMAIN_PCT,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    ref.meta.write_text(json.dumps(info, indent=2))
    return info


def pack_models(sim_dir: Path, artifacts: Path, out: Path, onnx: bool = True) -> dict:
    """Write everything for the model repo into ``out`` (replaced if it exists)."""
    if out.exists():
        shutil.rmtree(out)
    meta = json.loads(CatalogPaths(sim_dir).meta.read_text())
    models = [m for m in (meta["model"], meta.get("head_model")) if m]
    for m in models:
        for f in ("encoder.pt", "config.json"):
            if (artifacts / "encoder" / m / f).exists():
                _copy(artifacts / "encoder" / m / f, out / "encoder" / m / f)
    if meta.get("head_model"):
        head_dir = artifacts / "artefact_head" / meta["head_model"]
        _copy(head_dir / "head.pt", out / "artefact_head" / meta["head_model"] / "head.pt")

    # Benchmark results for every method, so the Model insights page has something to show.
    for kind, sub in (("baselines", ""), ("encoder", "eval")):
        for d in sorted((artifacts / kind).glob("*")):
            for f in INSIGHT_FILES:
                src = d / sub / f
                if src.exists():
                    _copy(src, out / kind / d.name / sub / f)
    for result in sorted((artifacts / "artefact_head").glob("*/test.json")):
        _copy(result, out / "artefact_head" / result.parent.name / "test.json")

    reference = pack_reference(sim_dir, out / REFERENCE)
    _copy(Path(__file__).with_name("model_card.md"), out / "README.md")

    if onnx:
        from roman_explorer.catalog import load_head
        from roman_explorer.demo import onnx_models
        from roman_explorer.train.ssl import load_encoder

        enc = load_encoder(artifacts / "encoder" / meta["model"] / "encoder.pt")
        onnx_models.export(onnx_models.AnomalyNet(enc), out / "onnx" / "anomaly.onnx", "embedding")
        if meta.get("head_model"):
            henc = load_encoder(artifacts / "encoder" / meta["head_model"] / "encoder.pt")
            head = load_head(artifacts / "artefact_head" / meta["head_model"] / "head.pt", henc.dim)
            net = onnx_models.ArtefactNet(henc, head)
            onnx_models.export(net, out / "onnx" / "artefact.onnx", "probs")

    files = sorted(p for p in out.rglob("*") if p.is_file())
    return {
        "models": models,
        "reference": reference,
        "files": len(files),
        "megabytes": round(sum(p.stat().st_size for p in files) / 1e6, 1),
    }


def _list_files(repo: str) -> list[tuple[str, int | None]]:
    url = f"https://huggingface.co/api/models/{repo}"
    r = requests.get(url, params={"blobs": "true"}, timeout=30)
    r.raise_for_status()
    return [(s["rfilename"], s.get("size")) for s in r.json()["siblings"]]


def download_models(
    artifacts: Path,
    catalog_root: Path,
    repo: str = HUB_REPO,
    max_mbps: float | None = 4.0,
    include_onnx: bool = False,
) -> list[str]:
    """Fetch the model repo into ``artifacts/`` and ``catalog_root/reference``.

    Files already present with the right size are skipped, so it is safe to run again.
    """
    from roman_explorer.ingest.openuniverse import _stream, set_rate_limit

    set_rate_limit(max_mbps * 1e6 / 8 if max_mbps else None)
    got = []
    try:
        for name, size in _list_files(repo):
            if name in ("README.md", ".gitattributes") or (
                name.startswith("onnx/") and not include_onnx
            ):
                continue
            dst = (catalog_root if name.startswith(REFERENCE + "/") else artifacts) / name
            if dst.exists() and (size is None or dst.stat().st_size == size):
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            with tmp.open("wb") as f:
                for chunk in _stream(f"https://huggingface.co/{repo}/resolve/main/{name}"):
                    f.write(chunk)
            tmp.replace(dst)
            got.append(name)
            log.info("downloaded %s", name)
    finally:
        set_rate_limit(None)
    return got
