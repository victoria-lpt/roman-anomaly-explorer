# Nancy Grace Roman Anomaly Explorer

Keep up with new images from the Nancy Grace Roman Space Telescope and find the unusual
things in them.

Roman's images reach the public [MAST archive](https://roman-docs.stsci.edu/data-handbook/accessing-wfi-data/the-roman-archive-in-mast/)
every day. With one click the explorer checks what's new, fetches a few images, finds every
source in them and ranks the sources by how unusual they look: odd galaxy shapes, close pairs,
arcs, and instrument artefacts such as satellite trails or diffraction spikes. You get the
latest images with their most unusual objects ringed, and can open any object to look closer.

Rankings are suggestions for a closer look, not discoveries.

**[Try the demo in your browser →](https://huggingface.co/spaces/victoria-lpt/roman-anomaly-explorer)**
A snapshot of 6,000 objects from the first real Roman images, with Try it running the models
in the browser. No install needed.

![Overview: the latest Roman image with its most unusual objects ringed](assets/overview.jpg)

## What you can do

**See what's new.** The overview shows when data was last downloaded and how many new
images are waiting in MAST. **Check for new data** asks MAST, and **Fetch** downloads a
few images with a progress bar. Each image is about 200 MB, the download is
bandwidth-capped, and the image is deleted after scoring. Only a downsampled copy is kept for
viewing.

**Look at every image in full.** The most unusual 1% of objects are ringed in gold; click
one to open it. Switch between the top 1%, all detections or no markers, and between a
fitted view and full size.

![A full Roman detector image with the most unusual objects ringed](assets/image.jpg)

**Open any object.** View the cutout in asinh, linear or log stretch, see its measurements,
where it sits in the full image and the most similar objects. Mark it as interesting, normal,
an artefact or unsure, and export your verdicts as CSV.

![Object page: cutout, measurements and artefact classifier](assets/object.jpg)

**Browse the rankings.** The anomalies page lists everything from most to least unusual,
with filters for star or galaxy, signal-to-noise, artefacts, and **new since last run**.

**Explore the embedding map.** A 2D map of how the model sees every object: similar-looking
objects sit together, and the unusual ones stand out. Zoom, pan and click any point.

![Embedding map coloured by how unusual each object is](assets/map.jpg)

**Try it.** Add a lensing-like arc, a second galaxy, a satellite trail or a cosmic ray to a
real cutout and watch the score change live.

![Try it: an arc added to a galaxy and the score moving](assets/try.jpg)

**Check how well it works.** Every model is scored on the same held-out patch of sky with
known anomalies injected at a range of strengths.

![Model insights: every method scored on the same benchmark](assets/insights.jpg)

## Get started

You need Python 3.12 with [uv](https://docs.astral.sh/uv/) and Node.js 20 or newer.

```bash
git clone https://github.com/victoria-lpt/roman-anomaly-explorer.git
cd roman-anomaly-explorer
uv sync
(cd web && npm install && npm run build)
uv run roman-explorer download-models    # trained models from Hugging Face, ~40 MB
```

The [models](https://huggingface.co/victoria-lpt/roman-anomaly-explorer) come with 50,000
simulated reference objects, which new real objects are compared with. Then fetch real Roman
images and open the app:

```bash
uv run roman-explorer monitor --dry-run          # what's new in MAST, without downloading
uv run roman-explorer monitor --images 3         # fetch and score up to 3 new images
uv run roman-explorer serve --catalog real       # http://127.0.0.1:8790
```

From then on, use **Check for new data** and **Fetch** in the app, or run `monitor` from a
scheduled job. All downloads are bandwidth-capped (`--max-mbps`, 4 Mbit/s by default).

### Train the models yourself

To rebuild everything from public simulated Roman images: about 1.3 GB of downloads and an hour
of training on an 8-core CPU (no GPU needed).

```bash
uv run roman-explorer ingest-sim -n 150 --max-mbps 4   # simulated exposures → cutouts
uv run roman-explorer prepare                          # train/val/test sky regions
uv run roman-explorer benchmark                        # injected anomalies for scoring
uv run roman-explorer train-encoder --augment standard --seed 1   # anomaly model
uv run roman-explorer train-encoder --augment physics  # model for the artefact classifier
uv run roman-explorer artefact-head --ckpt artifacts/encoder/simclr_physics_s0/encoder.pt
uv run roman-explorer build-catalog --name final \
    --ckpt artifacts/encoder/simclr_standard_s1/encoder.pt \
    --head artifacts/artefact_head/simclr_physics_s0/head.pt
```

With a `final` catalog built here, the monitor uses it instead of the downloaded reference,
and `serve --catalog final` opens the full simulated catalog (150k objects, no full images).
`pack-models` writes these models in the layout `download-models` expects.

## Static demo

The same app can run with no server at all: a snapshot of the catalog is exported as plain
files, and Try it and similarity search run in the browser with
[onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/).

```bash
uv run --group demo roman-explorer export-demo --catalog real   # ~75 MB snapshot in web/demo-data
(cd web && npm run build:demo)                                  # web/dist-demo
python -m http.server 8000 --directory web/dist-demo            # http://localhost:8000
```

The snapshot holds the most unusual 5% of objects plus a random sample (6,000 by default,
`--objects`), their cutouts, the full images and both models. `web/dist-demo` can be copied to
any static host; the [live demo](https://huggingface.co/spaces/victoria-lpt/roman-anomaly-explorer)
is a static Hugging Face Space. Verdicts are kept in the browser, and
checking or fetching new data needs the full app.

## How it works

1. **Cutouts.** Every detected source becomes a 64×64 stamp in units of the local background
   noise.
2. **Encoder.** A small CNN trained with SimCLR on the cutouts themselves, with no labels,
   turns each stamp into 256 numbers. Similar-looking objects get similar numbers.
3. **Score.** An object's anomaly score is its mean distance to its 10 nearest neighbours
   among ordinary objects. Far from everything means unusual.
4. **Artefacts.** A second classifier flags cosmic rays, trails, hot columns and diffraction
   spikes so they can be hidden from the ranking. It runs on an encoder trained only with
   changes the telescope could make (rotation, position, depth, seeing, brightness), which
   keeps the sharp details artefacts are made of.
5. **Drift.** New real objects are compared with the simulated training data. The overview
   shows the share of objects unlike anything the models have seen, per run.

On a held-out sky region the encoder finds injected anomalies with an AUROC of 0.76 ± 0.01
(3 seeds), against 0.67 for the best pixel-space baseline.

## Limitations

- The models are trained on simulated images from
  [OpenUniverse 2024](https://irsa.ipac.caltech.edu/data/theory/openuniverse2024/overview.html).
  On the first real images about a third of the objects fall outside what they saw in
  training, mostly in crowded star fields. Treat rankings there with care.
- The artefact classifier does not transfer to real images yet, so nothing is hidden as an
  artefact in the real catalog.
- Only calibrated F158 detector images are fetched for now.

## Development

```bash
uv run --group demo pytest -m "not network"
uvx pre-commit install
(cd web && npm test)        # TypeScript ports of the injections vs Python
(cd web && npm run dev)     # frontend with hot reload, next to `serve`
```

## Licence

MIT. See [LICENSE](LICENSE). Roman images come from MAST and simulated images from
OpenUniverse 2024; both are public NASA data.
