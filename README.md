# Roman Watch

Find the unusual things in Nancy Grace Roman Space Telescope images.

Roman Watch cuts Roman Wide Field Instrument images into small stamps around every detected
source and ranks them by how unusual they look: odd galaxy shapes, close pairs, arcs, and
instrument artefacts such as satellite trails or diffraction spikes. Rankings are suggestions
for a closer look, not discoveries.

## Quick start

```bash
uv sync
uv run romanwatch ingest-sim -n 20 --max-mbps 4   # stream simulated exposures into cutouts
uv run romanwatch stats                           # what's on disk
uv run romanwatch prepare                         # sky-region train/val/test splits
uv run romanwatch benchmark                       # build the injection benchmark
uv run romanwatch baseline                        # score the benchmark with the baselines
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
4. **Encoder** — a small CNN trained with SimCLR on the cutouts themselves (no labels), using
   augmentations limited to what the telescope could change: rotation, position, depth, seeing
   and brightness. An object's anomaly score is its distance to the nearest ordinary objects in
   the learned embedding space.
5. **Artefacts** — a small classifier on the embeddings flags cosmic rays, trails, hot columns
   and diffraction spikes so they can be hidden from the ranking.

## Web app

```bash
uv run romanwatch build-catalog --ckpt artifacts/encoder/<run>/encoder.pt \
    --head artifacts/artefact_head/<run>/head.pt
(cd web && npm install && npm run build)
uv run romanwatch serve --catalog <run>          # http://127.0.0.1:8790
```

Browse the most unusual objects, open any object to see similar ones and give feedback, explore
the embedding map, add arcs, mergers or trails to a real cutout and watch the score change live,
and compare models on the benchmark. For frontend development run `npm run dev` in `web/`
alongside `serve`.

## Limitation

Trained and evaluated on simulated images; real Roman data may look different.

## Development

```bash
uv run pytest -m "not network"
uvx pre-commit install
```
