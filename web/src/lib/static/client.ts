// The API, answered in the browser from a static snapshot (`roman-explorer export-demo`).
// Same shapes as the server; Try It and similarity search run here with onnxruntime-web.

import type {
  AnomalyQuery,
  ArtefactClass,
  ExposureDetail,
  ExposureSummary,
  FeedbackLabel,
  Injection,
  Insights,
  MapData,
  MonitorCheck,
  MonitorStatus,
  ObjectDetail,
  ObjectSummary,
  Overview,
  Stretch,
  TryResult,
} from "../api";
import * as inject from "./inject";
import { image, type Image } from "./ndimage";
import { renderStamp } from "./render";

const BASE = `${import.meta.env.BASE_URL}demo/`;
const FEEDBACK_KEY = "roman-explorer-feedback";

interface Meta {
  n_objects: number;
  shard: number;
  stamp_size: number;
  dim: number;
  n_bank: number;
  k: number;
  classes: ArtefactClass[];
  models: string[];
  pools: { hosts: number[]; donors: number[]; psfs: number[] };
  lut: number[][];
}

interface Objects {
  gid: number[];
  exposure: number[];
  x: number[];
  y: number[];
  ra: number[];
  dec: number[];
  snr: number[];
  flux: number[];
  area: number[];
  ellipticity: number[];
  kind: ObjectSummary["kind"][];
  truth_type: string[];
  split: string[];
  anomaly_score: number[];
  anomaly_pct: number[];
  artefact_class: ArtefactClass[];
  artefact_prob: number[];
  map_x: (number | null)[];
  map_y: (number | null)[];
  is_new: boolean[];
  probs?: Record<ArtefactClass, number[]>;
  in_domain?: boolean[];
  sim_distance?: number[];
}

interface Data {
  meta: Meta;
  objects: Objects;
  overview: Overview;
  exposures: ExposureSummary[];
  index: Map<number, number>;
  byScore: number[];
}

async function json<T>(name: string): Promise<T> {
  const r = await fetch(BASE + name);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} — ${name}`);
  return r.json() as Promise<T>;
}

async function binary(name: string): Promise<ArrayBuffer> {
  const r = await fetch(BASE + name);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} — ${name}`);
  return r.arrayBuffer();
}

function once<T>(f: () => Promise<T>): () => Promise<T> {
  let p: Promise<T> | null = null;
  return () => {
    p ??= f().catch((e) => {
      p = null;
      throw e;
    });
    return p;
  };
}

/** IEEE half floats (little endian) to Float32Array. */
export function fromFloat16(buf: ArrayBuffer): Float32Array {
  const u = new Uint16Array(buf);
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) {
    const h = u[i];
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    out[i] = e === 0 ? s * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024);
  }
  return out;
}

const data = once(async (): Promise<Data> => {
  const [meta, objects, overview, exposures] = await Promise.all([
    json<Meta>("meta.json"),
    json<Objects>("objects.json"),
    json<Overview>("overview.json"),
    json<{ items: ExposureSummary[] }>("exposures.json"),
  ]);
  const index = new Map(objects.gid.map((g, i) => [g, i]));
  const byScore = objects.gid.map((_, i) => i).sort((a, b) => objects.anomaly_score[b] - objects.anomaly_score[a]);
  return { meta, objects, overview, exposures: exposures.items, index, byScore };
});

const embeddings = once(async () => fromFloat16(await binary("embeddings.bin")));
const bank = once(async () => fromFloat16(await binary("bank.bin")));
const scores = once(async () => new Float32Array(await binary("scores.bin")));
const shards = new Map<number, Promise<Float32Array>>();

async function stampOf(gid: number): Promise<Image> {
  const d = await data();
  const i = d.index.get(gid);
  if (i === undefined) throw new Error(`object ${gid} is not in this demo snapshot`);
  const s = Math.floor(i / d.meta.shard);
  let shard = shards.get(s);
  if (!shard) {
    shard = binary(`stamps/${String(s).padStart(3, "0")}.bin`).then(fromFloat16);
    shard.catch(() => shards.delete(s));
    shards.set(s, shard);
  }
  const n = d.meta.stamp_size;
  const off = (i % d.meta.shard) * n * n;
  return image(n, n, (await shard).subarray(off, off + n * n));
}

// --- feedback (kept in this browser) --------------------------------------------------------

function readFeedback(): Record<string, FeedbackLabel> {
  try {
    return JSON.parse(localStorage.getItem(FEEDBACK_KEY) ?? "{}");
  } catch {
    return {};
  }
}

function writeFeedback(fb: Record<string, FeedbackLabel>): void {
  try {
    localStorage.setItem(FEEDBACK_KEY, JSON.stringify(fb));
  } catch {
    // private mode or storage full: verdicts just don't persist
  }
}

// --- helpers ---------------------------------------------------------------------------

function summary(d: Data, i: number, fb = readFeedback()): ObjectSummary {
  const o = d.objects;
  return {
    gid: o.gid[i],
    kind: o.kind[i],
    snr: o.snr[i],
    ra: o.ra[i],
    dec: o.dec[i],
    anomaly_score: o.anomaly_score[i],
    anomaly_pct: o.anomaly_pct[i],
    artefact_class: o.artefact_class[i],
    artefact_prob: o.artefact_prob[i],
    feedback: fb[o.gid[i]] ?? null,
    is_new: o.is_new[i],
  };
}

function row(d: Data, gid: number): number {
  const i = d.index.get(gid);
  if (i === undefined) throw new Error(`object ${gid} is not in this demo snapshot`);
  return i;
}

async function neighbours(vec: Float32Array, k: number, exclude?: number): Promise<ObjectSummary[]> {
  const [d, emb] = await Promise.all([data(), embeddings()]);
  const dim = d.meta.dim;
  let norm = 0;
  for (const v of vec) norm += v * v;
  norm = Math.sqrt(norm) || 1;
  const n = d.meta.n_objects;
  const sims = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < dim; j++) s += emb[i * dim + j] * vec[j];
    sims[i] = s / norm;
  }
  if (exclude !== undefined) sims[exclude] = -Infinity;
  const top = Array.from(sims.keys())
    .sort((a, b) => sims[b] - sims[a])
    .slice(0, k);
  const fb = readFeedback();
  return top.map((i) => ({ ...summary(d, i, fb), similarity: Math.round(sims[i] * 1e4) / 1e4 }));
}

async function percentileOf(score: number): Promise<number> {
  const s = await scores();
  let lo = 0;
  let hi = s.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (s[mid] < score) lo = mid + 1;
    else hi = mid;
  }
  return (lo / s.length) * 100;
}

/** Mean cosine distance to the k nearest bank vectors, as KNNScorer.score does. */
async function knnScore(vec: Float32Array): Promise<number> {
  const [d, b] = await Promise.all([data(), bank()]);
  const dim = d.meta.dim;
  let norm = 0;
  for (const v of vec) norm += v * v;
  norm = Math.sqrt(norm) || 1;
  const best = new Float64Array(d.meta.k).fill(Infinity);
  for (let i = 0; i < d.meta.n_bank; i++) {
    let s = 0;
    for (let j = 0; j < dim; j++) s += b[i * dim + j] * vec[j];
    const dist = 1 - s / norm;
    if (dist < best[best.length - 1]) {
      let p = best.length - 1;
      while (p > 0 && best[p - 1] > dist) {
        best[p] = best[p - 1];
        p--;
      }
      best[p] = dist;
    }
  }
  return best.reduce((a, v) => a + v, 0) / best.length;
}

// --- models (loaded on first Try It) --------------------------------------------------------

type Ort = typeof import("onnxruntime-web/wasm");
type Session = Awaited<ReturnType<Ort["InferenceSession"]["create"]>>;

const runtime = once(async (): Promise<Ort> => {
  const ort = await import("onnxruntime-web/wasm");
  ort.env.wasm.numThreads = 1;
  return ort;
});
const sessions = new Map<string, Promise<Session>>();

async function runModel(name: string, stamp: Image): Promise<Float32Array> {
  const ort = await runtime();
  let s = sessions.get(name);
  if (!s) {
    s = ort.InferenceSession.create(`${BASE}models/${name}.onnx`);
    s.catch(() => sessions.delete(name));
    sessions.set(name, s);
  }
  const session = await s;
  const input = new ort.Tensor("float32", Float32Array.from(stamp.data), [1, stamp.h, stamp.w]);
  const out = await session.run({ stamps: input });
  return out[session.outputNames[0]].data as Float32Array;
}

// --- the API ---------------------------------------------------------------------------

const imageCache = new Map<string, Promise<string>>();

export const staticApi = {
  overview: async (): Promise<Overview> => {
    const d = await data();
    const fb = readFeedback();
    const counts = { interesting: 0, normal: 0, artefact: 0, uncertain: 0 } as Record<FeedbackLabel, number>;
    for (const v of Object.values(fb)) counts[v] += 1;
    return {
      ...d.overview,
      feedback: counts,
      top_anomalies: d.overview.top_anomalies.map((o) => ({ ...o, feedback: fb[o.gid] ?? null })),
      last_run: d.overview.last_run,
    };
  },

  anomalies: async (q: AnomalyQuery): Promise<{ total: number; items: ObjectSummary[] }> => {
    const d = await data();
    const o = d.objects;
    const anyNew = o.is_new.some(Boolean);
    const sel = d.byScore.filter(
      (i) =>
        o.snr[i] >= (q.min_snr ?? 0) &&
        (!q.new_only || !anyNew || o.is_new[i]) &&
        (q.hide_artefacts === false || o.artefact_class[i] === "clean") &&
        (!q.kind || q.kind === "all" || o.kind[i] === q.kind),
    );
    const off = q.offset ?? 0;
    const fb = readFeedback();
    return { total: sel.length, items: sel.slice(off, off + (q.limit ?? 48)).map((i) => summary(d, i, fb)) };
  },

  object: async (gid: number): Promise<ObjectDetail> => {
    const d = await data();
    const i = row(d, gid);
    const o = d.objects;
    const exp = d.exposures[o.exposure[i]];
    return {
      ...summary(d, i),
      exposure_id: exp.exposure_id,
      x: o.x[i],
      y: o.y[i],
      flux: o.flux[i],
      area: o.area[i],
      ellipticity: o.ellipticity[i],
      split: o.split[i],
      truth_type: o.truth_type[i],
      in_domain: o.in_domain ? o.in_domain[i] : null,
      sim_distance: o.sim_distance ? o.sim_distance[i] : null,
      has_preview: exp.preview !== null,
      artefact_probs: o.probs
        ? (Object.fromEntries(d.meta.classes.map((c) => [c, o.probs![c][i]])) as Record<ArtefactClass, number>)
        : undefined,
    };
  },

  similar: async (gid: number, k = 20) => {
    const [d, emb] = await Promise.all([data(), embeddings()]);
    const i = row(d, gid);
    const dim = d.meta.dim;
    return { gid, items: await neighbours(emb.slice(i * dim, (i + 1) * dim), k, i) };
  },

  image: (gid: number, stretch: Stretch = "asinh", size = 128): Promise<string> => {
    const key = `${gid}/${stretch}/${size}`;
    let p = imageCache.get(key);
    if (!p) {
      p = Promise.all([data(), stampOf(gid)]).then(([d, s]) => renderStamp(s.data, s.w, d.meta.lut, stretch, size));
      p.catch(() => imageCache.delete(key));
      imageCache.set(key, p);
    }
    return p;
  },

  setFeedback: async (gid: number, label: FeedbackLabel | null) => {
    const fb = readFeedback();
    if (label) fb[gid] = label;
    else delete fb[gid];
    writeFeedback(fb);
    return { gid, feedback: label };
  },

  map: async (): Promise<MapData> => {
    const d = await data();
    const o = d.objects;
    const kinds = [...new Set(o.kind)].sort();
    const rows = o.gid.map((_, i) => i).filter((i) => o.map_x[i] !== null);
    return {
      kinds,
      classes: d.meta.classes,
      gid: rows.map((i) => o.gid[i]),
      x: rows.map((i) => o.map_x[i]!),
      y: rows.map((i) => o.map_y[i]!),
      pct: rows.map((i) => Math.round(o.anomaly_pct[i] * 10) / 10),
      kind: rows.map((i) => kinds.indexOf(o.kind[i])),
      cls: rows.map((i) => d.meta.classes.indexOf(o.artefact_class[i])),
    };
  },

  tryIt: async (body: { gid?: number; injection: Injection; strength: number; seed: number }): Promise<TryResult> => {
    const d = await data();
    const rng = inject.seeded(body.seed);
    const gid = body.gid ?? rng.choice(d.meta.pools.hosts);
    const i = row(d, gid);
    const base = await stampOf(gid);
    const a = body.strength;
    let stamp: Image;
    switch (body.injection) {
      case "arc":
        stamp = inject.arc(base, rng, a);
        break;
      case "merger":
        stamp = inject.merger(base, await stampOf(rng.choice(d.meta.pools.donors)), rng, a);
        break;
      case "point_on_galaxy":
        stamp = inject.pointOnGalaxy(base, await stampOf(rng.choice(d.meta.pools.psfs)), rng, a);
        break;
      case "trail":
        stamp = inject.trail(base, rng, a);
        break;
      case "cosmic_ray":
        stamp = inject.cosmicRay(base, rng, a);
        break;
      case "hot_column":
        stamp = inject.hotColumn(base, rng, a);
        break;
      default:
        stamp = base;
    }
    const vec = await runModel("anomaly", stamp);
    const score = await knnScore(vec);
    const out: TryResult = {
      gid,
      injection: body.injection,
      strength: a,
      image: renderStamp(stamp.data, stamp.w, d.meta.lut, "asinh", 256),
      anomaly_score: Math.round(score * 1e4) / 1e4,
      anomaly_pct: Math.round((await percentileOf(score)) * 100) / 100,
      base_anomaly_pct: d.objects.anomaly_pct[i],
      neighbours: await neighbours(vec, 8),
    };
    if (d.meta.models.includes("artefact")) {
      const p = await runModel("artefact", stamp);
      out.artefact_probs = Object.fromEntries(
        d.meta.classes.map((c, j) => [c, Math.round(p[j] * 1e4) / 1e4]),
      ) as Record<ArtefactClass, number>;
    }
    return out;
  },

  insights: () => json<Insights>("insights.json"),

  feedbackCsvHref: (): string => {
    const fb = readFeedback();
    const lines = ["gid,label"];
    for (const [g, l] of Object.entries(fb)) lines.push(`${g},${l}`);
    return URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
  },

  monitor: async (): Promise<MonitorStatus> => ({ enabled: false }),

  exposures: async () => ({ items: (await data()).exposures }),

  exposure: async (id: string): Promise<ExposureDetail> => {
    const d = await data();
    const e = d.exposures.findIndex((x) => x.exposure_id === id);
    if (e < 0) throw new Error(`image ${id} not found`);
    const s = d.exposures[e];
    const o = d.objects;
    const rows = o.gid.map((_, i) => i).filter((i) => o.exposure[i] === e);
    return {
      exposure_id: id,
      program: s.program ?? "",
      detector: s.detector ?? "",
      run_id: s.run_id ?? null,
      ingested_at: s.ingested_at ?? "",
      preview: s.preview,
      objects: {
        gid: rows.map((i) => o.gid[i]),
        x: rows.map((i) => o.x[i]),
        y: rows.map((i) => o.y[i]),
        pct: rows.map((i) => o.anomaly_pct[i]),
      },
    };
  },

  previewUrl: (id: string) => `${BASE}previews/${encodeURIComponent(id)}.jpg`,

  monitorCheck: async (): Promise<MonitorCheck> => {
    throw new Error("Checking MAST needs the full app; this is a static demo.");
  },
  monitorFetch: async (_images: number): Promise<{ started: boolean }> => {
    throw new Error("Fetching from MAST needs the full app; this is a static demo.");
  },
};
