import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { TileGrid } from "../components/CutoutTile";
import { ErrorBox, PageHeader, ProbBars, Spinner } from "../components/ui";
import { api, type Injection } from "../lib/api";
import { INJECTION_LABEL, pctColor, topLabel } from "../lib/format";

const INJECTIONS = Object.keys(INJECTION_LABEL) as Injection[];

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

function Gauge({ pct, base }: { pct: number; base: number }) {
  return (
    <div>
      <div className="relative h-3 overflow-hidden rounded-full bg-gradient-to-r from-space-700 via-cyan-400/60 to-gold-400">
        <div className="absolute top-0 h-full w-0.5 bg-ink-500" style={{ left: `${base}%` }} title="original" />
      </div>
      <div className="relative h-5">
        <div
          className="absolute -top-4 h-5 w-5 -translate-x-1/2 rounded-full border-2 border-space-950 shadow-lg transition-all duration-300"
          style={{ left: `${pct}%`, background: pctColor(pct) }}
        />
      </div>
      <div className="flex justify-between text-[11px] text-ink-500">
        <span>ordinary</span>
        <span>rarest</span>
      </div>
    </div>
  );
}

export default function TryIt() {
  const [params, setParams] = useSearchParams();
  const gidParam = params.get("gid");
  const [seed, setSeed] = useState(1);
  const [injection, setInjection] = useState<Injection>("arc");
  const [strength, setStrength] = useState(15);
  const s = useDebounced(strength, 150);

  // With no gid in the URL, the server picks a random galaxy from the seed; pin it after the
  // first response so changing the injection keeps the same host.
  const q = useQuery({
    queryKey: ["try", gidParam, injection, s, seed],
    queryFn: () =>
      api.tryIt({ gid: gidParam ? Number(gidParam) : undefined, injection, strength: s, seed }),
    placeholderData: keepPreviousData,
  });
  useEffect(() => {
    if (!gidParam && q.data) setParams({ gid: String(q.data.gid) }, { replace: true });
  }, [gidParam, q.data, setParams]);

  const r = q.data;
  return (
    <>
      <PageHeader
        title="Try it"
        subtitle="Add something unusual to a real cutout and watch the model react live. The encoder never saw any of these injections during training."
      />
      <div className="grid gap-6 lg:grid-cols-[360px_minmax(0,1fr)]">
        <div className="panel space-y-6 p-5">
          <div>
            <div className="mb-2 text-xs uppercase tracking-wider text-ink-500">Add</div>
            <div className="space-y-1.5">
              {INJECTIONS.map((inj) => (
                <button
                  key={inj}
                  onClick={() => setInjection(inj)}
                  className={`block w-full rounded-lg border px-3 py-2 text-left text-sm transition ${
                    injection === inj
                      ? "border-cyan-400/70 bg-cyan-400/10 text-ink-100"
                      : "border-space-700 text-ink-300 hover:bg-space-850"
                  }`}
                >
                  {INJECTION_LABEL[inj]}
                </button>
              ))}
            </div>
          </div>
          <div className={injection === "none" ? "opacity-40" : ""}>
            <div className="mb-2 flex justify-between text-xs uppercase tracking-wider text-ink-500">
              <span>Strength</span>
              <span className="num normal-case text-ink-300">{strength}σ peak</span>
            </div>
            <input
              type="range"
              min={1}
              max={80}
              value={strength}
              disabled={injection === "none"}
              onChange={(e) => setStrength(Number(e.target.value))}
              className="w-full accent-cyan-400"
            />
          </div>
          <div className="flex gap-2">
            <button
              onClick={() => {
                setParams({});
                setSeed((x) => x + 1);
              }}
              className="flex-1 rounded-lg border border-space-700 px-3 py-2 text-sm text-ink-300 hover:bg-space-850"
            >
              New galaxy
            </button>
            <button
              onClick={() => setSeed((x) => x + 1)}
              className="flex-1 rounded-lg border border-space-700 px-3 py-2 text-sm text-ink-300 hover:bg-space-850"
            >
              Re-roll placement
            </button>
          </div>
        </div>

        <div>
          {q.isPending && <Spinner label="Running the encoder" />}
          {q.isError && <ErrorBox error={q.error} />}
          {r && (
            <div className={`space-y-6 transition-opacity ${q.isFetching ? "opacity-70" : ""}`}>
              <div className="grid gap-6 md:grid-cols-[minmax(0,320px)_1fr]">
                <img src={r.image} alt="Modified cutout" className="pixelated aspect-square w-full rounded-2xl border border-space-700" />
                <div className="panel space-y-6 p-5">
                  <div>
                    <div className="mb-1 text-xs uppercase tracking-wider text-ink-500">How unusual it looks</div>
                    <div className="num mb-4 text-3xl font-semibold" style={{ color: pctColor(r.anomaly_pct) }}>
                      {topLabel(r.anomaly_pct)}
                    </div>
                    <Gauge pct={r.anomaly_pct} base={r.base_anomaly_pct} />
                    <p className="mt-2 text-xs text-ink-500">
                      The grey tick is the original object ({topLabel(r.base_anomaly_pct)}).
                    </p>
                  </div>
                  {r.artefact_probs && (
                    <div>
                      <div className="mb-3 text-xs uppercase tracking-wider text-ink-500">Artefact classifier</div>
                      <ProbBars probs={r.artefact_probs} />
                    </div>
                  )}
                </div>
              </div>
              <div>
                <h2 className="mb-3 font-semibold">Closest real objects</h2>
                <TileGrid items={r.neighbours.slice(0, 6)} size={128} />
              </div>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
