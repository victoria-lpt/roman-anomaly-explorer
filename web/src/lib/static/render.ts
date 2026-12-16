// Draws sigma-unit stamps the way src/roman_explorer/api/render.py does: stretch, magma
// colour map, origin at the bottom, nearest-neighbour upscaling.

import type { Stretch } from "../api";

function percentile(sorted: Float64Array, p: number): number {
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

export function normalise(stamp: ArrayLike<number>, stretch: Stretch): Float64Array {
  const n = stamp.length;
  const v = new Float64Array(n);
  let lo: number;
  let hi: number;
  if (stretch === "asinh") {
    for (let i = 0; i < n; i++) v[i] = Math.asinh(stamp[i] / 3);
    lo = Math.asinh(-1 / 3);
    hi = percentile(Float64Array.from(v).sort(), 99.8);
  } else if (stretch === "linear") {
    for (let i = 0; i < n; i++) v[i] = stamp[i];
    lo = -2;
    hi = percentile(Float64Array.from(v).sort(), 99.5);
  } else {
    for (let i = 0; i < n; i++) v[i] = Math.log10(Math.max(stamp[i] + 3, 1e-3));
    const s = Float64Array.from(v).sort();
    lo = percentile(s, 1);
    hi = percentile(s, 99.8);
  }
  hi = Math.max(hi, lo + 1e-3);
  for (let i = 0; i < n; i++) v[i] = Math.min(Math.max((v[i] - lo) / (hi - lo), 0), 1);
  return v;
}

export function renderStamp(
  stamp: ArrayLike<number>,
  side: number,
  lut: number[][],
  stretch: Stretch,
  size: number,
): string {
  const v = normalise(stamp, stretch);
  const small = document.createElement("canvas");
  small.width = small.height = side;
  const ctx = small.getContext("2d")!;
  const img = ctx.createImageData(side, side);
  for (let y = 0; y < side; y++)
    for (let x = 0; x < side; x++) {
      const c = lut[Math.floor(v[(side - 1 - y) * side + x] * 255)];
      const o = (y * side + x) * 4;
      img.data[o] = c[0];
      img.data[o + 1] = c[1];
      img.data[o + 2] = c[2];
      img.data[o + 3] = 255;
    }
  ctx.putImageData(img, 0, 0);
  if (size === side) return small.toDataURL("image/png");
  const big = document.createElement("canvas");
  big.width = big.height = size;
  const g = big.getContext("2d")!;
  g.imageSmoothingEnabled = false;
  g.drawImage(small, 0, 0, size, size);
  return big.toDataURL("image/png");
}
