---
license: mit
library_name: pytorch
pipeline_tag: image-feature-extraction
tags:
  - astronomy
  - astrophysics
  - anomaly-detection
  - self-supervised-learning
  - simclr
  - onnx
  - roman-space-telescope
---

# Nancy Grace Roman Anomaly Explorer: models

The trained models behind the
[Nancy Grace Roman Anomaly Explorer](https://github.com/victoria-lpt/roman-anomaly-explorer),
a tool that keeps up with new Roman Space Telescope images in MAST and ranks every source by
how unusual it looks. With these files you can run the tool without training anything:

```bash
uv run roman-explorer download-models      # ~40 MB, bandwidth-capped
uv run roman-explorer monitor --images 3   # fetch and score new Roman images
uv run roman-explorer serve --catalog real
```

Try it without installing anything in the
[browser demo](https://huggingface.co/spaces/victoria-lpt/roman-anomaly-explorer).

## What's here

| Path | What it is |
|---|---|
| `encoder/simclr_standard_s1/encoder.pt` | Anomaly encoder: 64×64 cutout → 256 numbers (1.2M parameters) |
| `encoder/simclr_physics_s0/encoder.pt` | Encoder the artefact classifier runs on |
| `artefact_head/simclr_physics_s0/head.pt` | Artefact classifier: clean, cosmic ray, trail, hot column, diffraction spike |
| `onnx/anomaly.onnx`, `onnx/artefact.onnx` | The same models for ONNX Runtime, taking raw cutouts |
| `reference/` | 50,000 simulated reference embeddings with star/galaxy labels, and the drift threshold |
| `encoder/*/eval`, `baselines/`, `artefact_head/*/test.json` | Benchmark results for every method |

Inputs are 64×64 single-band cutouts in units of the local background noise (sigma). The
PyTorch encoders expect the asinh stretch `asinh(x / 3) / 4` applied first; the ONNX models
include it.

## How the models were trained

- **Data:** 149,519 sources from 152 simulated Roman WFI exposures, H158 band, from
  [OpenUniverse 2024](https://irsa.ipac.caltech.edu/data/theory/openuniverse2024/overview.html).
  Train, validation and test come from different patches of sky.
- **Encoders:** a small ResNet trained with SimCLR, without labels, for 30 epochs on a CPU.
  "Standard" uses the usual SimCLR augmentations; "physics" uses only changes the telescope
  could make (rotation, position, depth, seeing, brightness).
- **Anomaly score:** mean cosine distance to the 10 nearest ordinary objects in the
  embedding space.
- **Artefact classifier:** a small MLP trained on injected artefacts.

## How well they work

Scored on a held-out region of simulated sky, with known anomalies (mergers, arcs, point
sources on galaxies) and artefacts injected at a range of strengths:

| Method | Anomaly AUROC |
|---|---|
| Encoder, standard augmentations (3 seeds) | **0.760 ± 0.007** |
| Encoder, physics augmentations (3 seeds) | 0.682 ± 0.001 |
| PCA + nearest neighbours | 0.665 |
| PCA + Isolation Forest | 0.649 |
| Untrained encoder | 0.577 |

The published anomaly encoder (seed 1) scores 0.768 AUROC and 0.59 precision at 100 on the
test region. The artefact classifier reaches a macro-F1 of 0.70.

## Limitations

- Trained on simulated images only. On the first real Roman images about a third of the
  objects fall outside what the models saw, mostly in crowded star fields; the tool reports
  this share as drift.
- The artefact classifier does not transfer to real images: it calls many ordinary stars
  cosmic rays. It also flags about half of injected anomalies as artefacts on the benchmark.
- With the reference embeddings instead of the full simulated catalog, star/galaxy labels for
  real objects agree 98% of the time; scores and drift are identical.
- Rankings are suggestions for a closer look, not discoveries.

## Licence

MIT. Simulated images from OpenUniverse 2024 and real images from MAST are public NASA data.
