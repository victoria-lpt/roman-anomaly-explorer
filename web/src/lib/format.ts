import type { ArtefactClass, FeedbackLabel, Injection } from "./api";

export const ARTEFACT_LABEL: Record<ArtefactClass, string> = {
  clean: "Clean",
  cosmic_ray: "Cosmic ray",
  trail: "Trail",
  hot_column: "Hot column",
  spike: "Diffraction spike",
};

export const ARTEFACT_COLOR: Record<ArtefactClass, string> = {
  clean: "#5ad1e6",
  cosmic_ray: "#f0718a",
  trail: "#c792ea",
  hot_column: "#f5b544",
  spike: "#a3e06b",
};

export const INJECTION_LABEL: Record<Injection, string> = {
  none: "Nothing (original)",
  arc: "Lensing-like arc",
  merger: "Second galaxy (merger)",
  point_on_galaxy: "Point source on galaxy",
  trail: "Satellite trail",
  cosmic_ray: "Cosmic ray",
  hot_column: "Hot detector column",
};

export const FEEDBACK_LABEL: Record<FeedbackLabel, string> = {
  interesting: "Interesting",
  normal: "Normal",
  artefact: "Artefact",
  uncertain: "Unsure",
};

export const METHOD_LABEL: Record<string, string> = {
  pca_iforest: "PCA + Isolation Forest",
  pca_knn: "PCA + nearest neighbours",
  random_init_s0: "Untrained encoder",
};

export function methodLabel(name: string): string {
  if (METHOD_LABEL[name]) return METHOD_LABEL[name];
  const m = name.match(/^simclr_(physics|standard)_s(\d+)$/);
  if (m) return `Encoder · ${m[1] === "physics" ? "physics augs" : "standard augs"} · seed ${m[2]}`;
  const g = name.match(/^simclr_(physics|standard)$/);
  if (g) return `Encoder · ${g[1] === "physics" ? "physics augs" : "standard augs"}`;
  return name;
}

/** Short form of an encoder run name, e.g. "standard s1". */
export function shortModel(name: string): string {
  const m = name.match(/^simclr_(physics|standard)_s(\d+)$/);
  return m ? `${m[1]} s${m[2]}` : name;
}

export const fmtInt = (n: number) => n.toLocaleString("en-US");
export const fmtPct = (p: number, digits = 1) => `${p.toFixed(digits)}%`;

export function topLabel(pct: number): string {
  const top = 100 - pct;
  if (top < 0.1) return "top 0.1%";
  if (top < 1) return `top ${top.toFixed(1)}%`;
  return `top ${Math.round(top)}%`;
}

export function timeAgo(epochSeconds: number): string {
  const s = Date.now() / 1000 - epochSeconds;
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}

export function pctColor(pct: number): string {
  if (pct >= 99) return "#f5b544";
  if (pct >= 95) return "#f8cb75";
  if (pct >= 80) return "#5ad1e6";
  return "#7d869f";
}
