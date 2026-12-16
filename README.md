# Nancy Grace Roman Anomaly Explorer

Find the unusual things in Nancy Grace Roman Space Telescope images.

Roman Anomaly Explorer cuts Roman Wide Field Instrument images into small stamps around every detected
source and ranks them by how unusual they look: odd galaxy shapes, close pairs, arcs, and
instrument artefacts such as satellite trails or diffraction spikes. Rankings are suggestions
for a closer look, not discoveries.

![Overview: the most unusual objects right now](assets/overview.jpg)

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
4. **Encoder** — a small CNN trained with SimCLR on the cutouts themselves (no labels). An
   object's anomaly score is its distance to the nearest ordinary objects in the learned
   embedding space.
5. **Artefacts** — a small classifier flags cosmic rays, trails, hot columns and diffraction
   spikes so they can be hidden from the ranking. It runs on a second encoder trained with
   augmentations limited to what the telescope could change (rotation, position, depth, seeing,
   brightness), which keeps the sharp details artefacts are made of.

```bash
uv run roman-explorer train-encoder --augment standard   # ~1 h on an 8-core CPU, then evaluates
uv run roman-explorer artefact-head --ckpt artifacts/encoder/simclr_physics_s0/encoder.pt
```

On the held-out sky region the encoder finds injected anomalies with an AUROC of 0.76 ± 0.01
(3 seeds), against 0.67 for the best pixel-space baseline.

![Model insights: every method scored on the same benchmark](assets/insights.jpg)

## Web app

```bash
uv run roman-explorer build-catalog --name final \
    --ckpt artifacts/encoder/simclr_standard_s0/encoder.pt \
    --head artifacts/artefact_head/simclr_physics_s0/head.pt
(cd web && npm install && npm run build)
uv run roman-explorer serve --catalog final          # http://127.0.0.1:8790
```

Browse the most unusual objects, open any object to see similar ones and give feedback, explore
the embedding map, add arcs, mergers or trails to a real cutout and watch the score change live,
and compare models on the benchmark. Your verdicts can be exported as CSV. For frontend
development run `npm run dev` in `web/` alongside `serve`.

![Try it: add an arc to a real galaxy and watch the score change](assets/try.jpg)

## Real Roman images

Roman's first public images are in [MAST](https://roman-docs.stsci.edu/data-handbook/accessing-wfi-data/the-roman-archive-in-mast/).
The monitor checks for new calibrated F158 detector images, fetches a few per run (about
200 MB each, bandwidth-capped), cuts and scores them with the same models, and deletes the
images afterwards.

```bash
uv run roman-explorer monitor --dry-run          # what's new, without downloading
uv run roman-explorer monitor --images 3         # fetch and score up to 3 new images
uv run roman-explorer serve --catalog real       # browse them; "New since last run" filter
```

In the app, the overview has **Check for new data** and **Fetch** buttons that do the same,
with a progress bar, and shows when data was last downloaded and which images. A downsampled
copy of each full detector image is kept, so every object can be seen in place.

New objects are compared with every real object seen so far. The app also tracks drift: the
share of real objects unlike anything in the simulated training data. The artefact classifier,
trained on simulated artefacts, does not transfer to real images, so nothing is hidden as an
artefact there.

## Limitation

Trained and evaluated on simulated images. On the first real images about half the objects
fall outside what the models saw in training, mostly in crowded star fields.

## Development

```bash
uv run pytest -m "not network"
uvx pre-commit install
```
