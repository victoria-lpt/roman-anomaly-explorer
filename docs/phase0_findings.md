# Phase 0 — data spike findings

Date: 2026-12-11. Data: OpenUniverse 2024 simulated Roman Wide-Area Survey, H158 filter.

## Data source (verified)

- Public bucket `s3://nasa-irsa-simulations/openuniverse2024/roman/full/RomanWAS/`, anonymous
  HTTPS access, HTTP range requests supported.
- **2,583 H158 pointings × 18 detectors (SCAs).**
- One exposure = one detector: `simple_model` gzipped FITS, ~36 MB, 4088×4088,
  extensions `SCI` (float64), `ERR` (float32), `DQ` (uint32).
- Truth index per exposure (~3.6 MB text): `object_id, ra, dec, x, y, realized_flux, flux,
  mag, obj_type` with `obj_type ∈ {galaxy, star, transient}`. ~26k objects per detector, most far
  below the detection limit.

## Gotchas

| Finding | Consequence |
|---|---|
| Truth `x, y` are **1-based** (match WCS after −1) | Converted to 0-based in `parse_truth` |
| `ERR` median ≈ background level (76), but measured background σ ≈ 12 | `ERR` is not a per-pixel σ here; noise is estimated empirically with `Background2D` |
| `DQ` is all zeros — no detector artefacts simulated | Artefacts (cosmic rays, trails, hot columns) must be injected for the artefact head |
| Truth includes objects outside the detector (x, y < 0 or > 4088) | Filtered before matching |
| Bright stars produce long diffraction spikes that fragment into separate detections | Free, realistic artefact class; `bright_dist` column flags them |
| Extended galaxies' centroids can sit > 2 px from the catalogue position | Match radius scales with `semimajor_axis` |
| photutils 3.x renamed `xcentroid`→`x_centroid`, `semimajor_sigma`→`semimajor_axis`, `npixels`→`n_pixels` | Updated |

## Pipeline

Stream exposure to a temp file → `Background2D` (128 px mesh) → Gaussian-smoothed
`detect_sources` at 5σ, ≥ 9 px → `SourceCatalog` → drop sources within 32 px of an edge →
truth match (labels for evaluation only) → 64×64 cutouts in units of local background σ,
float16 → atomic per-exposure shard (`.npy` + `.parquet`) → temp file deleted.

Shards are idempotent (re-runs skip finished exposures) and the run stops at the disk cap.

## Sizing

Sizing run: 24 random H158 exposures (distinct pointings, random SCA), 6 worker processes.

| Metric | Value |
|---|---|
| Exposures written | 23 (1 absent from the archive → now skipped with a warning) |
| Cutouts | 22,103 (median 973 per exposure at 5σ) |
| Disk per cutout | 8.3 KB (64×64 float16 + index row) |
| Total disk | 0.18 GB |
| Wall clock | 11 min 44 s (~31 s per exposure effective; download-bound) |
| Peak memory per worker | ~0.9 GB |
| Truth types | galaxy 84%, star 12%, unmatched 4%, transient 3 objects |
| SNR (10/50/90/99 %) | 29 / 59 / 256 / 2654 |
| Unmatched detections within 150 px of a bright source | 93% (diffraction-spike fragments) |

**Projection:** a 150k-cutout training set needs ~155 exposures, ~80 min of streaming and
~1.3 GB. Even 500k cutouts (~4.2 GB) fits the 10 GB cap.

**Decisions for Phase 1**

- Target ~150k cutouts from ~155 exposures; the cap is not the constraint, download time is.
- Transients are too rare at a single epoch (3 in 22k) to be an evaluation class; drop them.
- Diffraction-spike fragments (`bright_dist` < 150 px) form a natural artefact class alongside
  injected cosmic rays, trails and hot columns.
- Split by HEALPix cell (nside 32, ~1.8°). Exposures can straddle cells, so splits are assigned
  per cutout cell, and the split report will check that no pointing contributes to both
  train and test within the same cell.

![Phase 0 contact sheet](img/phase0_contact_sheet.png)
