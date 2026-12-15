# Nancy Grace Roman Anomaly Explorer

Find the unusual things in Nancy Grace Roman Space Telescope images.

Roman Anomaly Explorer cuts Roman Wide Field Instrument images into small stamps around every detected
source and ranks them by how unusual they look: odd galaxy shapes, close pairs, arcs, and
instrument artefacts such as satellite trails or diffraction spikes. Rankings are suggestions
for a closer look, not discoveries.

## Quick start

```bash
uv sync
uv run roman-explorer ingest-sim -n 20 --max-mbps 4   # stream simulated exposures into cutouts
uv run roman-explorer stats                           # what's on disk
uv run roman-explorer prepare                         # sky-region train/val/test splits
uv run roman-explorer benchmark                       # build the injection benchmark
uv run roman-explorer baseline                        # score the benchmark with the baselines
```

Images are streamed and discarded after cutting, so disk use stays small (about 1.3 GB for
150k cutouts; capped at 10 GB by default). `--max-mbps` limits download bandwidth.

## How it works

1. **Ingest** — downloads one detector image at a time from the public
   [OpenUniverse 2024](https://irsa.ipac.caltech.edu/data/theory/openuniverse2024/overview.html)
   simulated Roman survey, detects sources and saves 64×64 cutouts.
2. **Splits** — train, validation and test come from different patches of sky, so the same
   object never appears on both sides.
3. **Benchmark** — known anomalies and artefacts are injected into held-out cutouts at a range
   of strengths, so every method can be scored on how many it finds.
4. **Scoring** — PCA + Isolation Forest and PCA + nearest-neighbour baselines today; a
   self-supervised CNN encoder next.

## Limitation

Trained and evaluated on simulated images; real Roman data may look different.

## Development

```bash
uv run pytest -m "not network"
uvx pre-commit install
```
