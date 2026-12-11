# Roman Watch

ML-powered visual monitoring and exploration of imaging from the NASA Nancy Grace Roman
Space Telescope.

Roman Watch trains a self-supervised CNN encoder on Roman Wide Field Instrument cutouts and
uses it to rank unusual objects, find visually similar objects, flag instrumental artefacts,
and explore the embedding space. Anomalies are suggestions for inspection, not discoveries.

> Status: early development (Phase 0 — data spike).

## Plan

| Phase | Scope |
|---|---|
| 0 | Stream simulated exposures, read truth catalogs, detect sources, cut out, size the dataset |
| 1 | Dataset, sky-region splits, injection benchmark, baselines, MLflow |
| 2 | Self-supervised encoder (SimCLR, physics-aware augmentations), artefact head, ablation |
| 3 | Streamlit app: Anomalies, Similar Objects, Embedding Map, feedback |
| 4 | Nightly MAST monitor (cutouts only) with incremental scoring |
| 5 | Public Hugging Face demo |

## Data

Training data come from the public
[OpenUniverse 2024](https://irsa.ipac.caltech.edu/data/theory/openuniverse2024/overview.html)
simulated Roman Wide-Area Survey (`s3://nasa-irsa-simulations`, anonymous access). Exposures are
streamed, cut out and discarded, so the local footprint stays under a configurable cap
(default 10 GB).

## Development

```bash
uv sync
uv run pytest -m "not network"
uvx pre-commit install
```
