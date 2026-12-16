// TypeScript port of src/roman_explorer/synth/inject.py, for Try It in the static demo.
// Every injector returns a new stamp. The random draws happen in the same order as in Python,
// so with the same draws (see tests/inject.test.ts) the output matches to float precision.

import { binaryDilation, componentAt, gaussianFilter, image, shift, type Image } from "./ndimage.ts";

export interface Rng {
  /** Uniform float in [lo, hi). */
  uniform(lo: number, hi: number): number;
  /** Integer in [lo, hi). */
  integers(lo: number, hi: number): number;
  /** Uniform float in [0, 1). */
  random(): number;
  choice<T>(items: readonly T[]): T;
}

/** Small seeded generator (mulberry32). Not numpy's, so placements differ from the API. */
export function seeded(seed: number): Rng {
  let a = (seed * 0x9e3779b1) >>> 0;
  const random = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    random,
    uniform: (lo, hi) => lo + random() * (hi - lo),
    integers: (lo, hi) => lo + Math.floor(random() * (hi - lo)),
    choice: (items) => items[Math.floor(random() * items.length)],
  };
}

const STEPS = [-1, 0, 1] as const;

function copy(s: Image): Image {
  return { h: s.h, w: s.w, data: Float64Array.from(s.data) };
}

// --- artefacts ---------------------------------------------------------------------------

export function cosmicRay(stamp: Image, rng: Rng, amp: number): Image {
  const out = copy(stamp);
  const { h, w } = stamp;
  let y = rng.integers(8, h - 8);
  let x = rng.integers(8, w - 8);
  let step = [rng.choice(STEPS), rng.choice(STEPS)];
  const n = rng.integers(1, 9);
  for (let i = 0; i < n; i++) {
    out.data[y * w + x] += amp * rng.uniform(0.5, 1.0);
    if (rng.random() < 0.3) step = [rng.choice(STEPS), rng.choice(STEPS)];
    y = Math.min(Math.max(y + step[0], 0), h - 1);
    x = Math.min(Math.max(x + step[1], 0), w - 1);
  }
  return out;
}

export function trail(stamp: Image, rng: Rng, amp: number): Image {
  const { h, w } = stamp;
  const theta = rng.uniform(0, Math.PI);
  const offset = rng.uniform(-20, 20);
  const cy = (h - 1) / 2;
  const cx = (w - 1) / 2;
  const width = rng.uniform(0.6, 1.2);
  const out = copy(stamp);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const d = (x - cx) * Math.sin(theta) - (y - cy) * Math.cos(theta) - offset;
      out.data[y * w + x] += amp * Math.exp(-0.5 * (d / width) ** 2);
    }
  return out;
}

export function hotColumn(stamp: Image, rng: Rng, amp: number): Image {
  const out = copy(stamp);
  const { h, w } = stamp;
  const x = rng.integers(4, w - 4);
  const length = rng.integers(16, h + 1);
  const y0 = rng.integers(0, h - length + 1);
  for (let y = y0; y < y0 + length; y++) out.data[y * w + x] += amp * rng.uniform(0.8, 1.2);
  return out;
}

// --- anomalies ---------------------------------------------------------------------------

/** Soft mask of the central object's light, used to transplant sources without noise. */
export function sourceMask(stamp: Image, thresh = 1.5): Image {
  const { h, w } = stamp;
  const sm = gaussianFilter(stamp, 1.0);
  const above = new Uint8Array(h * w);
  for (let i = 0; i < h * w; i++) above[i] = sm.data[i] > thresh ? 1 : 0;
  const centre = componentAt(above, h, w, Math.floor(h / 2), Math.floor(w / 2)) ?? above;
  const m = binaryDilation(centre, h, w, 2);
  return gaussianFilter(image(h, w, m), 1.0);
}

function transplant(host: Image, donor: Image, dy: number, dx: number, amp: number): Image {
  const mask = sourceMask(donor);
  const src = image(donor.h, donor.w);
  let peak = -Infinity;
  for (let i = 0; i < src.data.length; i++) {
    src.data[i] = donor.data[i] * mask.data[i];
    peak = Math.max(peak, src.data[i]);
  }
  if (peak <= 0) return copy(host);
  for (let i = 0; i < src.data.length; i++) src.data[i] /= peak;
  const moved = shift(src, dy, dx);
  const out = copy(host);
  for (let i = 0; i < out.data.length; i++) out.data[i] += amp * moved.data[i];
  return out;
}

export function merger(host: Image, donor: Image, rng: Rng, amp: number): Image {
  const r = rng.uniform(5, 14);
  const phi = rng.uniform(0, 2 * Math.PI);
  return transplant(host, donor, r * Math.sin(phi), r * Math.cos(phi), amp);
}

export function pointOnGalaxy(host: Image, psf: Image, rng: Rng, amp: number): Image {
  const r = rng.uniform(1.5, 5);
  const phi = rng.uniform(0, 2 * Math.PI);
  return transplant(host, psf, r * Math.sin(phi), r * Math.cos(phi), amp);
}

export function arc(host: Image, rng: Rng, amp: number): Image {
  const { h, w } = host;
  const cy = (h - 1) / 2;
  const cx = (w - 1) / 2;
  const radius = rng.uniform(6, 14);
  const theta0 = rng.uniform(-Math.PI, Math.PI);
  const extent = (rng.uniform(60, 150) * Math.PI) / 180;
  const profile = image(h, w);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const rr = Math.hypot(y - cy, x - cx);
      const a = Math.atan2(y - cy, x - cx) - theta0;
      const dang = Math.atan2(Math.sin(a), Math.cos(a)); // wrapped to [-pi, pi]
      profile.data[y * w + x] =
        Math.exp(-0.5 * ((rr - radius) / 0.8) ** 2) * Math.exp(-0.5 * (dang / (extent / 2.5)) ** 2);
    }
  const smooth = gaussianFilter(profile, 0.7);
  let peak = -Infinity;
  for (const v of smooth.data) peak = Math.max(peak, v);
  const out = copy(host);
  for (let i = 0; i < out.data.length; i++) out.data[i] += (amp * smooth.data[i]) / peak;
  return out;
}
