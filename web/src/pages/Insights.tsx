import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { HBar, Legend, LineChart } from "../components/Charts";
import { ErrorBox, PageHeader, Segmented, Spinner } from "../components/ui";
import { api, type MethodResult } from "../lib/api";
import { ARTEFACT_COLOR, ARTEFACT_LABEL, methodLabel } from "../lib/format";

const PALETTE = ["#f5b544", "#5ad1e6", "#c792ea", "#a3e06b", "#f0718a", "#7d869f", "#f8cb75"];
const TYPE_LABEL: Record<string, string> = {
  merger: "Merger",
  point_on_galaxy: "Point source on galaxy",
  arc: "Arc",
  cosmic_ray: "Cosmic ray",
  trail: "Trail",
  hot_column: "Hot column",
  spike: "Diffraction spike",
};

type Stat = { mean: number; std: number };

/** One method, averaged over its training seeds (runs named <method>_s<seed>). */
interface MethodGroup {
  name: string;
  seeds: number;
  test: Record<string, Stat>;
  perType: Record<string, number>;
  recovery: MethodResult["recovery"];
}

function stat(v: number[]): Stat {
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  const std = v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1)) : 0;
  return { mean, std };
}

function groupMethods(methods: MethodResult[]): MethodGroup[] {
  const byName = new Map<string, MethodResult[]>();
  for (const m of methods) {
    const key = m.kind === "encoder" && m.name !== "random_init_s0" ? m.name.replace(/_s\d+$/, "") : m.name;
    byName.set(key, [...(byName.get(key) ?? []), m]);
  }
  return [...byName].map(([name, runs]) => {
    const test: Record<string, Stat> = {};
    for (const k of Object.keys(runs[0].test)) test[k] = stat(runs.map((r) => r.test[k]));
    const perType: Record<string, number> = {};
    for (const p of runs[0].per_type)
      perType[p.label] = stat(runs.map((r) => r.per_type.find((q) => q.label === p.label)?.auroc ?? 0)).mean;
    const recovery = runs[0].recovery.map((b, i) => ({
      ...b,
      recovered: b.recovered < 0 ? b.recovered : stat(runs.map((r) => r.recovery[i]?.recovered ?? 0)).mean,
    }));
    return { name, seeds: runs.length, test, perType, recovery };
  });
}

function MeanStd({ s, digits = 3 }: { s: Stat; digits?: number }) {
  return (
    <>
      {s.mean.toFixed(digits)}
      {s.std > 0 && <span className="text-ink-500"> ± {s.std.toFixed(digits)}</span>}
    </>
  );
}

export default function Insights() {
  const q = useQuery({ queryKey: ["insights"], queryFn: api.insights });
  const [label, setLabel] = useState("arc");

  const methods = useMemo(
    () =>
      groupMethods(q.data?.methods ?? []).sort(
        (a, b) => b.test.anomaly_auroc.mean - a.test.anomaly_auroc.mean,
      ),
    [q.data],
  );
  const color = (m: MethodGroup) => PALETTE[methods.indexOf(m) % PALETTE.length];

  if (q.isPending) return <Spinner />;
  if (q.isError) return <ErrorBox error={q.error} />;
  const heads = q.data.artefact_heads;
  const types = Object.keys(TYPE_LABEL).filter((t) => methods[0] && t in methods[0].perType);

  return (
    <>
      <PageHeader
        title="Model insights"
        subtitle="Every method is scored on the same held-out sky region, with known anomalies and artefacts injected at a range of strengths."
      />
      <section className="panel overflow-x-auto p-5">
        <h2 className="mb-4 font-semibold">Finding astrophysical anomalies</h2>
        <table className="w-full min-w-[640px] text-sm">
          <thead className="text-left text-xs uppercase tracking-wider text-ink-500">
            <tr>
              <th className="pb-3 font-medium">Method</th>
              <th className="pb-3 font-medium">AUROC</th>
              <th className="pb-3 text-right font-medium">AUPRC</th>
              <th className="pb-3 text-right font-medium">Precision@100</th>
            </tr>
          </thead>
          <tbody>
            {methods.map((m) => (
              <tr key={m.name} className="border-t border-space-800">
                <td className="py-3">
                  <span className="inline-flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full" style={{ background: color(m) }} />
                    {methodLabel(m.name)}
                    {m.seeds > 1 && <span className="text-xs text-ink-500">{m.seeds} seeds</span>}
                  </span>
                </td>
                <td className="w-1/3 py-3 pr-6">
                  <div className="flex items-center gap-3">
                    <HBar value={Math.max(0, m.test.anomaly_auroc.mean - 0.5)} max={0.5} color={color(m)} />
                    <span className="num w-28 whitespace-nowrap text-right">
                      <MeanStd s={m.test.anomaly_auroc} />
                    </span>
                  </div>
                </td>
                <td className="num whitespace-nowrap py-3 text-right">
                  <MeanStd s={m.test.anomaly_auprc} />
                </td>
                <td className="num whitespace-nowrap py-3 text-right">
                  <MeanStd s={m.test.anomaly_precision_at_100} digits={2} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-xs text-ink-500">
          AUROC bars start at 0.5 (random guessing). Encoders show mean ± std over training seeds.
          Anomaly prevalence in the scored pool is about 23%.
        </p>
      </section>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <section className="panel p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <h2 className="font-semibold">Recovery vs strength</h2>
            <Segmented
              value={label}
              onChange={setLabel}
              options={["arc", "merger", "point_on_galaxy", "trail"].map((t) => ({
                value: t,
                label: TYPE_LABEL[t].split(" ")[0],
              }))}
            />
          </div>
          <LineChart
            logX
            xLabel="injected peak strength"
            yLabel="found at 1% false-positive rate"
            series={methods.map((m) => ({
              name: methodLabel(m.name),
              color: color(m),
              points: m.recovery
                .filter((r) => r.label === label && r.recovered >= 0)
                .map((r) => ({ x: Math.sqrt(r.lo * r.hi), y: r.recovered })),
            }))}
          />
          <div className="mt-3">
            <Legend series={methods.map((m) => ({ name: methodLabel(m.name), color: color(m) }))} />
          </div>
        </section>
        <section className="panel overflow-x-auto p-5">
          <h2 className="mb-4 font-semibold">AUROC by anomaly type</h2>
          <table className="w-full text-sm">
            <thead className="text-left text-xs uppercase tracking-wider text-ink-500">
              <tr>
                <th className="pb-2 font-medium">Type</th>
                {methods.map((m) => (
                  <th key={m.name} className="pb-2 text-right font-medium" title={methodLabel(m.name)}>
                    <span className="inline-block h-2 w-2 rounded-full" style={{ background: color(m) }} />
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {types.map((t) => (
                <tr key={t} className="border-t border-space-800">
                  <td className="py-2 text-ink-300">{TYPE_LABEL[t]}</td>
                  {methods.map((m) => {
                    const v = m.perType[t];
                    const best = Math.max(...methods.map((x) => x.perType[t] ?? 0));
                    return (
                      <td key={m.name} className={`num py-2 text-right ${v === best ? "font-semibold text-ink-100" : "text-ink-500"}`}>
                        {v?.toFixed(2) ?? "—"}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </div>

      <section className="panel mt-6 overflow-x-auto p-5">
        <h2 className="mb-1 font-semibold">Artefact classifier</h2>
        <p className="mb-4 text-xs text-ink-500">
          F1 per class on the held-out region. The last column is how often a real astrophysical
          anomaly is wrongly called an artefact (lower is better).
        </p>
        {heads.length === 0 ? (
          <p className="text-sm text-ink-500">No classifiers trained yet.</p>
        ) : (
          <table className="w-full min-w-[640px] text-sm">
            <thead className="text-left text-xs uppercase tracking-wider text-ink-500">
              <tr>
                <th className="pb-2 font-medium">Features</th>
                <th className="pb-2 text-right font-medium">Macro F1</th>
                {Object.keys(heads[0].f1).map((c) => (
                  <th key={c} className="pb-2 text-right font-medium" style={{ color: ARTEFACT_COLOR[c as keyof typeof ARTEFACT_COLOR] }}>
                    {ARTEFACT_LABEL[c as keyof typeof ARTEFACT_LABEL]}
                  </th>
                ))}
                <th className="pb-2 text-right font-medium">Anomalies → artefact</th>
              </tr>
            </thead>
            <tbody>
              {heads.map((h) => (
                <tr key={h.name} className="border-t border-space-800">
                  <td className="py-2">{h.name === "pca" ? "PCA pixels" : methodLabel(h.name)}</td>
                  <td className="num py-2 text-right font-semibold">{h.macro_f1.toFixed(3)}</td>
                  {Object.values(h.f1).map((v, i) => (
                    <td key={i} className="num py-2 text-right text-ink-300">
                      {v.toFixed(2)}
                    </td>
                  ))}
                  <td className="num py-2 text-right text-ink-300">
                    {(h.anomalies_flagged_as_artefact * 100).toFixed(0)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </>
  );
}
