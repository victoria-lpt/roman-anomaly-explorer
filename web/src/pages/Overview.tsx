import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { TileGrid } from "../components/CutoutTile";
import MonitorPanel from "../components/MonitorPanel";
import ScatterCanvas, { type ScatterPoint } from "../components/ScatterCanvas";
import { ErrorBox, PageHeader, Spinner, Stat } from "../components/ui";
import { api, type ArtefactClass, type Overview as OverviewData } from "../lib/api";
import { ARTEFACT_COLOR, ARTEFACT_LABEL, fmtInt, methodLabel, shortModel, timeAgo } from "../lib/format";

export default function Overview() {
  const q = useQuery({ queryKey: ["overview"], queryFn: api.overview });
  const [hover, setHover] = useState<{ id: string; n: number; x: number; y: number } | null>(null);

  const sky = useMemo<ScatterPoint[]>(
    () =>
      (q.data?.sky ?? []).map((e, i) => ({
        id: i,
        x: e.ra,
        y: e.dec,
        r: 5,
        color: "rgba(90,209,230,0.85)",
      })),
    [q.data],
  );

  if (q.isPending) return <Spinner />;
  if (q.isError) return <ErrorBox error={q.error} />;
  const d = q.data;
  const artefacts = Object.entries(d.artefact_classes)
    .filter(([c]) => c !== "clean")
    .sort((a, b) => b[1] - a[1]) as [ArtefactClass, number][];
  const totalFeedback = Object.values(d.feedback).reduce((a, b) => a + b, 0);

  return (
    <>
      <PageHeader
        title="Overview"
        subtitle={
          d.source === "real"
            ? "Sources in real Roman images fetched from MAST, scored by how unusual they look compared with everything seen so far."
            : "Every detected source in the ingested Roman images, scored by how unusual it looks to a self-supervised encoder."
        }
      />
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Objects" value={fmtInt(d.n_objects)} hint="64×64 cutouts" />
        <Stat label="Exposures" value={fmtInt(d.n_exposures)} hint={`Roman WFI detectors, ${d.source === "real" ? "F158" : "H158 (simulated)"}`} />
        <Stat
          label="Model"
          value={<span className="text-lg">{d.model.model.startsWith("simclr") ? "SimCLR" : methodLabel(d.model.model)}</span>}
          hint={
            d.model.head_model && d.model.head_model !== d.model.model
              ? `anomalies: ${shortModel(d.model.model)} · artefacts: ${shortModel(d.model.head_model)}`
              : `built ${d.model.built_at}`
          }
        />
        <Stat
          label={d.last_run ? "Last run" : "Last ingest"}
          value={d.latest_ingest ? timeAgo(d.latest_ingest) : "—"}
          hint={
            <>
              {d.last_run && (
                <Link to="/anomalies" className="mb-0.5 block text-cyan-400 hover:underline">
                  {fmtInt(d.last_run.n_objects)} new objects from {d.last_run.n_images} images
                </Link>
              )}
              {totalFeedback ? (
                <>
                  {fmtInt(totalFeedback)} reviewed ·{" "}
                  <a href={api.feedbackCsvUrl} download className="text-cyan-400 hover:underline">
                    export CSV
                  </a>
                </>
              ) : (
                "nothing reviewed yet"
              )}
            </>
          }
        />
      </div>

      <MonitorPanel />

      <section className="mt-8">
        <div className="mb-3 flex items-baseline justify-between">
          <h2 className="text-lg font-semibold">Most unusual right now</h2>
          <Link to="/anomalies" className="text-sm text-cyan-400 hover:underline">
            See all →
          </Link>
        </div>
        <TileGrid items={d.top_anomalies} empty="No clean objects scored yet." />
      </section>

      <div className="mt-8 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <section className="panel p-5 lg:col-span-2">
          <h2 className="mb-1 font-semibold">Sky coverage</h2>
          <p className="mb-3 text-xs text-ink-500">One dot per exposure (RA increases to the left).</p>
          <div className="relative">
            <ScatterCanvas
              points={sky}
              height={300}
              invertX
              flipY
              onHover={(p, pos) =>
                setHover(p ? { id: d.sky[p.id].exposure_id, n: d.sky[p.id].n, ...pos } : null)
              }
            />
            {hover && (
              <div
                className="pointer-events-none absolute rounded-lg border border-space-700 bg-space-900 px-2.5 py-1.5 text-xs"
                style={{ left: hover.x + 12, top: hover.y + 12 }}
              >
                <div className="font-mono">{hover.id}</div>
                <div className="text-ink-500">{fmtInt(hover.n)} objects</div>
              </div>
            )}
          </div>
        </section>
        {d.domain ? (
          <DriftPanel domain={d.domain} runs={d.domain_by_run ?? []} />
        ) : (
        <section className="panel p-5">
          <h2 className="mb-4 font-semibold">Flagged as instrument artefacts</h2>
          <div className="space-y-3">
            {artefacts.map(([c, n]) => (
              <div key={c}>
                <div className="mb-1 flex justify-between text-sm">
                  <span style={{ color: ARTEFACT_COLOR[c] }}>{ARTEFACT_LABEL[c]}</span>
                  <span className="num text-ink-500">{fmtInt(n)}</span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-space-800">
                  <div
                    className="h-full rounded-full"
                    style={{ width: `${(n / d.n_objects) * 100 * 8}%`, background: ARTEFACT_COLOR[c] }}
                  />
                </div>
              </div>
            ))}
            {!artefacts.length && <p className="text-sm text-ink-500">No artefact classifier loaded.</p>}
          </div>
          <p className="mt-5 text-xs text-ink-500">
            Artefacts are hidden from the anomaly ranking by default, so it shows unusual sky, not
            detector problems.
          </p>
        </section>
        )}
      </div>
    </>
  );
}

function DriftPanel({
  domain,
  runs,
}: {
  domain: NonNullable<OverviewData["domain"]>;
  runs: NonNullable<OverviewData["domain_by_run"]>;
}) {
  const out = 1 - domain.in_domain_share;
  return (
    <section className="panel p-5">
      <h2 className="mb-1 font-semibold">Drift from training data</h2>
      <p className="mb-4 text-xs text-ink-500">
        Share of real objects unlike anything the models saw in simulation (further than{" "}
        {domain.percentile}% of held-out simulated objects).
      </p>
      <div className="num mb-4 text-3xl font-semibold text-gold-400">{(out * 100).toFixed(0)}%</div>
      <div className="space-y-2">
        {runs.map((r) => (
          <div key={r.run_id}>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-ink-300">
                Run {r.run_id} · {r.at.slice(0, 10)}
              </span>
              <span className="num text-ink-500">
                {((1 - r.in_domain) * 100).toFixed(0)}% of {fmtInt(r.n)}
              </span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-space-800">
              <div className="h-full rounded-full bg-gold-400" style={{ width: `${(1 - r.in_domain) * 100}%` }} />
            </div>
          </div>
        ))}
      </div>
      <p className="mt-5 text-xs text-ink-500">
        The artefact classifier was trained on simulated artefacts and does not transfer to real
        images, so nothing is hidden as an artefact here.
      </p>
    </section>
  );
}
