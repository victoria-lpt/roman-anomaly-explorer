// The few scipy.ndimage operations the injections need, on row-major (h, w) images.
// Behaviour follows scipy's defaults: gaussian_filter with truncate=4 and mode="reflect",
// label/binary_dilation with the 4-connected cross, shift with order=1 and mode="constant".

export interface Image {
  h: number;
  w: number;
  data: Float64Array;
}

export function image(h: number, w: number, data?: ArrayLike<number>): Image {
  return { h, w, data: data ? Float64Array.from(data) : new Float64Array(h * w) };
}

/** scipy "reflect" (half-sample symmetric): d c b a | a b c d | d c b a. */
function reflect(i: number, n: number): number {
  const period = 2 * n;
  i = ((i % period) + period) % period;
  return i < n ? i : period - i - 1;
}

function kernel(sigma: number, truncate = 4): Float64Array {
  const r = Math.floor(truncate * sigma + 0.5);
  const k = new Float64Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) sum += k[i + r] = Math.exp((-0.5 * i * i) / (sigma * sigma));
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  return k;
}

export function gaussianFilter(img: Image, sigma: number): Image {
  const { h, w } = img;
  const k = kernel(sigma);
  const r = (k.length - 1) / 2;
  const tmp = new Float64Array(h * w);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let j = -r; j <= r; j++) s += k[j + r] * img.data[reflect(y + j, h) * w + x];
      tmp[y * w + x] = s;
    }
  const out = new Float64Array(h * w);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let j = -r; j <= r; j++) s += k[j + r] * tmp[y * w + reflect(x + j, w)];
      out[y * w + x] = s;
    }
  return { h, w, data: out };
}

const CROSS = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
] as const;

/** The 4-connected component of `mask` containing (y, x), or null if that pixel is off. */
export function componentAt(mask: Uint8Array, h: number, w: number, y: number, x: number): Uint8Array | null {
  if (!mask[y * w + x]) return null;
  const out = new Uint8Array(h * w);
  const stack = [y * w + x];
  out[y * w + x] = 1;
  while (stack.length) {
    const p = stack.pop()!;
    const py = Math.floor(p / w);
    const px = p % w;
    for (const [dy, dx] of CROSS) {
      const ny = py + dy;
      const nx = px + dx;
      if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
      const q = ny * w + nx;
      if (mask[q] && !out[q]) {
        out[q] = 1;
        stack.push(q);
      }
    }
  }
  return out;
}

export function binaryDilation(mask: Uint8Array, h: number, w: number, iterations = 1): Uint8Array {
  let cur = mask;
  for (let it = 0; it < iterations; it++) {
    const next = new Uint8Array(h * w);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        if (cur[y * w + x]) {
          next[y * w + x] = 1;
          continue;
        }
        for (const [dy, dx] of CROSS) {
          const ny = y + dy;
          const nx = x + dx;
          if (ny >= 0 && ny < h && nx >= 0 && nx < w && cur[ny * w + nx]) {
            next[y * w + x] = 1;
            break;
          }
        }
      }
    cur = next;
  }
  return cur;
}

/** Bilinear shift by (dy, dx); samples from outside the image are 0. */
export function shift(img: Image, dy: number, dx: number): Image {
  const { h, w } = img;
  const out = new Float64Array(h * w);
  const eps = 1e-9;
  for (let y = 0; y < h; y++) {
    const sy = y - dy;
    if (sy < -eps || sy > h - 1 + eps) continue;
    const y0 = Math.min(Math.max(Math.floor(sy), 0), h - 1);
    const y1 = Math.min(y0 + 1, h - 1);
    const fy = Math.min(Math.max(sy - y0, 0), 1);
    for (let x = 0; x < w; x++) {
      const sx = x - dx;
      if (sx < -eps || sx > w - 1 + eps) continue;
      const x0 = Math.min(Math.max(Math.floor(sx), 0), w - 1);
      const x1 = Math.min(x0 + 1, w - 1);
      const fx = Math.min(Math.max(sx - x0, 0), 1);
      const d = img.data;
      out[y * w + x] =
        (1 - fy) * ((1 - fx) * d[y0 * w + x0] + fx * d[y0 * w + x1]) +
        fy * ((1 - fx) * d[y1 * w + x0] + fx * d[y1 * w + x1]);
    }
  }
  return { h, w, data: out };
}
