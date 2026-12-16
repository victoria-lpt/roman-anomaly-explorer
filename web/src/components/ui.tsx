import type { ReactNode } from "react";
import type { ArtefactClass } from "../lib/api";
import { ARTEFACT_COLOR, ARTEFACT_LABEL, pctColor, topLabel } from "../lib/format";

export function PageHeader({ title, subtitle, right }: { title: string; subtitle?: ReactNode; right?: ReactNode }) {
  return (
    <div className="mb-7 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        {subtitle && <p className="mt-1.5 max-w-2xl text-sm text-ink-500">{subtitle}</p>}
      </div>
      {right}
    </div>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="panel px-5 py-4">
      <div className="text-xs uppercase tracking-wider text-ink-500">{label}</div>
      <div className="num mt-1.5 text-2xl font-semibold">{value}</div>
      {hint && <div className="mt-1 text-xs text-ink-500">{hint}</div>}
    </div>
  );
}

export function PctBadge({ pct }: { pct: number }) {
  return (
    <span
      className="num rounded-md bg-space-950/80 px-1.5 py-0.5 text-[11px] font-medium"
      style={{ color: pctColor(pct) }}
      title={`More unusual than ${pct.toFixed(2)}% of all objects`}
    >
      {topLabel(pct)}
    </span>
  );
}

export function ArtefactBadge({ cls, prob }: { cls: ArtefactClass; prob?: number }) {
  if (cls === "clean") return null;
  return (
    <span
      className="rounded-md bg-space-950/80 px-1.5 py-0.5 text-[11px] font-medium"
      style={{ color: ARTEFACT_COLOR[cls] }}
      title={prob !== undefined ? `${(prob * 100).toFixed(0)}% confident` : undefined}
    >
      {ARTEFACT_LABEL[cls]}
    </span>
  );
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 py-10 text-sm text-ink-500">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-space-600 border-t-cyan-400" />
      {label}…
    </div>
  );
}

export function ErrorBox({ error }: { error: unknown }) {
  return (
    <div className="panel border-rose-400/40 p-5 text-sm text-rose-400">
      Something went wrong: {error instanceof Error ? error.message : String(error)}
    </div>
  );
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
}: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="inline-flex rounded-lg border border-space-700 bg-space-900 p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          onClick={() => onChange(o.value)}
          className={`rounded-md px-3 py-1 text-xs transition-colors ${
            value === o.value ? "bg-space-700 text-ink-100" : "text-ink-500 hover:text-ink-300"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function ProbBars({ probs }: { probs: Record<ArtefactClass, number> }) {
  const entries = (Object.entries(probs) as [ArtefactClass, number][]).sort((a, b) => b[1] - a[1]);
  return (
    <div className="space-y-2">
      {entries.map(([c, p]) => (
        <div key={c} className="flex items-center gap-3 text-xs">
          <span className="w-32 text-ink-300">{ARTEFACT_LABEL[c]}</span>
          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-space-800">
            <div className="h-full rounded-full" style={{ width: `${p * 100}%`, background: ARTEFACT_COLOR[c] }} />
          </div>
          <span className="num w-10 text-right text-ink-500">{(p * 100).toFixed(0)}%</span>
        </div>
      ))}
    </div>
  );
}
