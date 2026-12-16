// Typed client for the Roman Anomaly Explorer API. Every call goes through `api`; the static demo
// build (VITE_STATIC=1) swaps in a client that reads snapshot files and runs the models in the browser.

import { staticApi } from "./static/client";

export type ArtefactClass = "clean" | "cosmic_ray" | "trail" | "hot_column" | "spike";
export type Kind = "galaxy" | "star" | "spike" | "other";
export type Stretch = "asinh" | "linear" | "log";
export type FeedbackLabel = "interesting" | "normal" | "artefact" | "uncertain";
export type Injection =
  | "none"
  | "arc"
  | "merger"
  | "point_on_galaxy"
  | "trail"
  | "cosmic_ray"
  | "hot_column";

export interface ObjectSummary {
  gid: number;
  kind: Kind;
  snr: number;
  ra: number;
  dec: number;
  anomaly_score: number;
  anomaly_pct: number;
  artefact_class: ArtefactClass;
  artefact_prob: number;
  feedback: FeedbackLabel | null;
  is_new?: boolean;
  similarity?: number;
}

export interface ObjectDetail extends ObjectSummary {
  exposure_id: string;
  x: number;
  y: number;
  flux: number;
  area: number;
  ellipticity: number;
  split: string;
  truth_type: string;
  artefact_probs?: Record<ArtefactClass, number>;
  in_domain?: boolean | null;
  sim_distance?: number | null;
  has_preview?: boolean;
}

export interface PreviewMeta {
  src_shape: [number, number];
  source: "own" | "mast";
  width: number;
  height: number;
}

export interface ExposureSummary {
  exposure_id: string;
  program?: string;
  detector?: string;
  run_id?: number;
  ingested_at?: string;
  n: number;
  n_top1: number;
  top_pct: number;
  preview: PreviewMeta | null;
}

export interface ExposureDetail {
  exposure_id: string;
  program: string;
  detector: string;
  run_id: number | null;
  ingested_at: string;
  preview: PreviewMeta | null;
  objects: { gid: number[]; x: number[]; y: number[]; pct: number[] };
}

export interface Overview {
  model: {
    model: string;
    head_model?: string | null;
    n_bank: number; k: number; built_at: string; embedding_dim: number };
  n_objects: number;
  n_exposures: number;
  kinds: Record<string, number>;
  artefact_classes: Record<string, number>;
  latest_ingest: number | null;
  sky: { exposure_id: string; ra: number; dec: number; n: number }[];
  top_anomalies: ObjectSummary[];
  feedback: Record<FeedbackLabel, number>;
  source?: "simulated" | "real";
  last_run?: LastRun | null;
  artefact_labels?: boolean;
  domain?: { threshold: number; percentile: number; in_domain_share: number } | null;
  domain_by_run?: { run_id: number; at: string; n: number; in_domain: number }[];
  /** Present in the static demo: how many objects the snapshot holds, and when it was made. */
  demo?: { n_objects: number; built_at: string };
}

export interface LastRun {
  run_id: number;
  at: string | null;
  n_objects: number;
  n_images: number;
  n_runs: number;
  in_domain_share: number | null;
}

export interface MonitorImage {
  name: string;
  program: string;
  detector: string;
}

export interface MonitorJob {
  state: "idle" | "running" | "done" | "error";
  phase: "checking" | "downloading" | "scoring" | null;
  image: number;
  n_images: number;
  bytes: number;
  total: number | null;
  started_at: number | null;
  finished_at: number | null;
  error: string | null;
  summary: { processed: string[]; cutouts: number; new: number } | null;
}

export interface MonitorCheck {
  checked_at: string;
  since: string;
  available: number;
  new: number;
  newest_filedate: string | null;
}

export interface MonitorStatus {
  enabled: boolean;
  max_mbps?: number | null;
  last_download?: { run_id: number; at: string; cutouts: number; images: MonitorImage[] } | null;
  last_check?: MonitorCheck | null;
  job?: MonitorJob;
}

export interface AnomalyQuery {
  limit?: number;
  offset?: number;
  hide_artefacts?: boolean;
  kind?: "all" | Kind;
  min_snr?: number;
  new_only?: boolean;
}

export interface MapData {
  kinds: string[];
  classes: ArtefactClass[];
  gid: number[];
  x: number[];
  y: number[];
  pct: number[];
  kind: number[];
  cls: number[];
}

export interface TryResult {
  gid: number;
  injection: Injection;
  strength: number;
  image: string;
  anomaly_score: number;
  anomaly_pct: number;
  base_anomaly_pct: number;
  neighbours: ObjectSummary[];
  artefact_probs?: Record<ArtefactClass, number>;
}

export interface MethodResult {
  name: string;
  kind: "baseline" | "encoder";
  test: Record<string, number>;
  val: Record<string, number> | null;
  per_type: { label: string; group: string; n: number; auroc: number; auprc: number; recall_at_1pct_fpr: number }[];
  recovery: { lo: number; hi: number; n: number; recovered: number; label: string }[];
}

export interface Insights {
  methods: MethodResult[];
  artefact_heads: {
    name: string;
    macro_f1: number;
    anomalies_flagged_as_artefact: number;
    f1: Record<ArtefactClass, number>;
  }[];
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} — ${path}`);
  return r.json() as Promise<T>;
}

async function send<T>(method: string, path: string, body: unknown): Promise<T> {
  const r = await fetch(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} — ${path}`);
  return r.json() as Promise<T>;
}

function qs(params: object): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null) p.set(k, String(v));
  return p.toString();
}

const serverApi = {
  overview: () => get<Overview>("/api/overview"),
  anomalies: (q: AnomalyQuery) =>
    get<{ total: number; items: ObjectSummary[] }>(`/api/anomalies?${qs(q)}`),
  object: (gid: number) => get<ObjectDetail>(`/api/objects/${gid}`),
  similar: (gid: number, k = 20) =>
    get<{ gid: number; items: ObjectSummary[] }>(`/api/objects/${gid}/similar?k=${k}`),
  image: async (gid: number, stretch: Stretch = "asinh", size = 128) =>
    `/api/objects/${gid}/image.png?stretch=${stretch}&size=${size}`,
  setFeedback: (gid: number, label: FeedbackLabel | null) =>
    send<{ gid: number; feedback: FeedbackLabel | null }>("PUT", `/api/objects/${gid}/feedback`, {
      label,
    }),
  map: () => get<MapData>("/api/map"),
  tryIt: (body: { gid?: number; injection: Injection; strength: number; seed: number }) =>
    send<TryResult>("POST", "/api/try", body),
  insights: () => get<Insights>("/api/insights"),
  feedbackCsvHref: () => "/api/feedback.csv",
  monitor: () => get<MonitorStatus>("/api/monitor"),
  exposures: () => get<{ items: ExposureSummary[] }>("/api/exposures"),
  exposure: (id: string) => get<ExposureDetail>(`/api/exposures/${encodeURIComponent(id)}`),
  previewUrl: (id: string) => `/api/exposures/${encodeURIComponent(id)}/preview.jpg`,
  monitorCheck: () => send<MonitorCheck>("POST", "/api/monitor/check", {}),
  monitorFetch: (images: number) =>
    send<{ started: boolean }>("POST", "/api/monitor/fetch", { images }),
};

export const STATIC = import.meta.env.VITE_STATIC === "1";

export const api: typeof serverApi = STATIC ? staticApi : serverApi;
