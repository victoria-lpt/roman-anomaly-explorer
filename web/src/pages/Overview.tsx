import { useQuery } from "@tanstack/react-query";
import { useMemo, useState, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import { TileGrid } from "../components/CutoutTile";
import FullImage, { type Marker } from "../components/FullImage";
import MonitorPanel from "../components/MonitorPanel";
import ScatterCanvas, { type ScatterPoint } from "../components/ScatterCanvas";
import { ErrorBox, SectionHeading, Spinner } from "../components/ui";
import {
  api,
  type ArtefactClass,
  type ExposureSummary,
  type Overview as OverviewData,
} from "../lib/api";
import { ARTEFACT_COLOR, ARTEFACT_LABEL, fmtInt, methodLabel, shortModel, timeAgo } from "../lib/format";

export default function Overview() {
  const q = useQuery({ queryKey: ["overview"], queryFn: api.overview });
  const ex = useQuery({ queryKey: ["exposures"], queryFn: api.exposures });
  const [selected, setSelected] = useState<string | null>(null);

  if (q.isPending) return <Spinner />;
  if (q.isError) return <ErrorBox error={q.error} />;
  const d = q.data;
  const real = d.source === "real";
  const previews = (ex.data?.items ?? []).filter((e) => e.preview);
  const current = previews.find((e) => e.exposure_id === selected) ?? previews[0];

  return (
    <>
      {d.demo ? <DemoBar demo={d.demo} total={d.n_objects} /> : <MonitorPanel />}
      <section className="grid gap-x-10 gap-y-6 lg:grid-cols-[auto_minmax(0,1fr)]">
        <div className="order-2 w-full lg:order-1 lg:w-[min(52vh,520px)]">
          {current ? <HeroImage e={current} /> : <SkyCoverage d={d} height={380} />}
        </div>

        <div className="order-1 flex flex-col gap-6 lg:order-2">
          <div>
            <p className="eyebrow mb-3">
              {real ? "Real Roman WFI images · F158 · from MAST" : "Simulated Roman survey · OpenUniverse 2024"}
            </p>
            <h1 className="text-2xl font-semibold leading-tight tracking-tight sm:text-[1.9rem]">
              {real ? "The most unusual sources in Roman's first images" : "The most unusual sources in a simulated Roman sky"}
            </h1>
            <p className="mt-3 max-w-xl text-sm leading-relaxed text-ink-500">
              Every detected source is cut into a 64×64 stamp and scored by how unlike its nearest
              neighbours it looks to a self-supervised encoder. Rankings are suggestions for a
              closer look, not discoveries.
            </p>
          </div>

          <Stats d={d} />

          {previews.length > 1 && (
            <ImageStrip items={previews} current={current} lastRun={d.last_run?.run_id} onSelect={setSelected} />
          )}

        </div>
      </section>

      <section className="mt-10">
        <SectionHeading
          title="Most unusual right now"
          right={
            <Link to="/anomalies" className="text-sm text-cyan-400 hover:underline">
              See all →
            </Link>
          }
        />
        <TileGrid items={d.top_anomalies} empty="No clean objects scored yet." />
      </section>

      <div className="mt-14 grid grid-cols-1 gap-x-10 gap-y-14 lg:grid-cols-2">
        {d.domain ? <Drift domain={d.domain} runs={d.domain_by_run ?? []} /> : <Artefacts d={d} />}
        {current ? (
          <section>
            <SectionHeading title="Sky coverage" />
            <SkyCoverage d={d} height={260} bare />
          </section>
        ) : (
          <HowItWorks />
        )}
      </div>
    </>
  );
}

function DemoBar({ demo, total }: { demo: NonNullable<OverviewData["demo"]>; total: number }) {
  return (
    <section className="mb-6 flex flex-wrap items-center gap-x-6 gap-y-3 border border-gold-400/30 bg-gold-400/[0.04] px-5 py-3">
      <div className="min-w-0 flex-1">
        <div className="text-sm font-semibold text-ink-100">Demo snapshot from {demo.built_at}</div>
        <div className="mt-0.5 text-xs text-ink-500">
          {fmtInt(demo.n_objects)} of {fmtInt(total)} objects: the most unusual 5% and a random sample.
          Everything runs in your browser, including the models in Try it.
        </div>
      </div>
      <a
        href="https://github.com/victoria-lpt/roman-anomaly-explorer"
        target="_blank"
        rel="noopener noreferrer"
        className="rounded-xs border border-gold-400/70 px-4 py-2 text-sm font-medium text-gold-400 hover:bg-gold-400/10"
      >
        Run it yourself to fetch new data →
      </a>
    </section>
  );
}

function Stats({ d }: { d: OverviewData }) {
  const totalFeedback = Object.values(d.feedback).reduce((a, b) => a + b, 0);
  const model = d.model.model.startsWith("simclr") ? "SimCLR" : methodLabel(d.model.model);
  return (
    <dl className="grid grid-cols-2 gap-px overflow-hidden border-y border-space-700 bg-space-700 xl:grid-cols-4">
      <Cell label="Objects" value={fmtInt(d.n_objects)} hint="64×64 cutouts" />
      <Cell
        label={d.source === "real" ? "Images" : "Exposures"}
        value={fmtInt(d.n_exposures)}
        hint={`WFI detectors · ${d.source === "real" ? "F158" : "H158"}`}
      />
      <Cell
        label="Model"
        value={model}
        hint={
          d.model.head_model && d.model.head_model !== d.model.model
            ? `${shortModel(d.model.model)} · artefacts ${shortModel(d.model.head_model)}`
            : `built ${d.model.built_at}`
        }
      />
      <Cell
        label={d.last_run ? "Last run" : "Last ingest"}
        value={d.latest_ingest ? timeAgo(d.latest_ingest) : "—"}
        hint={
          <>
            {d.last_run && (
              <Link to="/anomalies" className="text-cyan-400 hover:underline">
                {fmtInt(d.last_run.n_objects)} new from {d.last_run.n_images} images
              </Link>
            )}
            {d.last_run && " · "}
            {totalFeedback ? (
              <>
                {fmtInt(totalFeedback)} reviewed ·{" "}
                <a href="#" onClick={(e) => { e.currentTarget.href = api.feedbackCsvHref(); }} download="roman-anomaly-explorer-feedback.csv" className="text-cyan-400 hover:underline">
                  CSV
                </a>
              </>
            ) : (
              "none reviewed"
            )}
          </>
        }
      />
    </dl>
  );
}

function Cell({ label, value, hint }: { label: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="bg-space-950 px-4 py-3.5 first:pl-0">
      <dt className="eyebrow">{label}</dt>
      <dd className="num mt-1.5 text-2xl font-semibold tracking-tight">{value}</dd>
      {hint && <dd className="mt-1 text-xs text-ink-500">{hint}</dd>}
    </div>
  );
}

function HeroImage({ e }: { e: ExposureSummary }) {
  const nav = useNavigate();
  const q = useQuery({ queryKey: ["exposure", e.exposure_id], queryFn: () => api.exposure(e.exposure_id) });
  const markers = useMemo<Marker[]>(() => {
    const o = q.data?.objects;
    if (!o) return [];
    const out: Marker[] = [];
    for (let i = 0; i < o.gid.length; i++)
      if (o.pct[i] >= 99) out.push({ gid: o.gid[i], x: o.x[i], y: o.y[i], kind: "top" });
    return out;
  }, [q.data]);

  return (
    <figure>
      <div className="relative overflow-hidden border border-space-700 bg-black">
        <FullImage
          key={e.exposure_id}
          src={api.previewUrl(e.exposure_id)}
          meta={e.preview!}
          markers={markers}
          onMarker={(gid) => nav(`/object/${gid}`)}
        />
        <Link
          to={`/images/${e.exposure_id}`}
          className="absolute right-3 top-3 rounded-xs border border-ink-100/20 bg-space-950/75 px-2.5 py-1 text-xs text-ink-100 backdrop-blur hover:border-cyan-400/70"
        >
          Open full image →
        </Link>
      </div>
      <figcaption className="mt-2.5 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 text-xs text-ink-500">
        <span className="truncate font-mono text-ink-300">{e.exposure_id}</span>
        <span>
          {e.program && `Program ${e.program} · `}
          {e.detector} · {fmtInt(e.n)} objects ·{" "}
          <span className="text-gold-400">◯ {e.n_top1} in the top 1%</span>
        </span>
      </figcaption>
    </figure>
  );
}

function ImageStrip({
  items,
  current,
  lastRun,
  onSelect,
}: {
  items: ExposureSummary[];
  current?: ExposureSummary;
  lastRun?: number;
  onSelect: (id: string) => void;
}) {
  return (
    <div>
      <div className="mb-2.5 flex items-baseline justify-between">
        <span className="eyebrow">Full images · {items.length}</span>
        <Link to="/images" className="text-xs text-cyan-400 hover:underline">
          All images →
        </Link>
      </div>
      <div className="grid grid-cols-6 gap-1.5 xl:max-w-[560px]">
        {items.map((e) => {
          const active = e.exposure_id === current?.exposure_id;
          return (
            <button
              key={e.exposure_id}
              type="button"
              onClick={() => onSelect(e.exposure_id)}
              title={`${e.detector} · ${e.exposure_id}`}
              className={`relative aspect-square overflow-hidden border transition ${
                active ? "border-cyan-400" : "border-space-700 opacity-60 hover:opacity-100"
              }`}
            >
              <img src={api.previewUrl(e.exposure_id)} alt="" loading="lazy" className="h-full w-full object-cover" />
              {lastRun !== undefined && e.run_id === lastRun && (
                <span className="absolute left-0 top-0 bg-cyan-400 px-1 text-[9px] font-semibold uppercase text-space-950">
                  new
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}

function SkyCoverage({ d, height, bare = false }: { d: OverviewData; height: number; bare?: boolean }) {
  const [hover, setHover] = useState<{ id: string; n: number; x: number; y: number } | null>(null);
  const sky = useMemo<ScatterPoint[]>(
    () => d.sky.map((_, i) => ({ id: i, x: d.sky[i].ra, y: d.sky[i].dec, r: 5, color: "rgba(90,209,230,0.85)" })),
    [d],
  );
  return (
    <div className={bare ? "" : "border border-space-700 bg-space-900 p-4"}>
      {!bare && <p className="eyebrow mb-3">Sky coverage · one dot per exposure</p>}
      <div className="relative">
        <ScatterCanvas
          points={sky}
          height={height}
          invertX
          flipY
          onHover={(p, pos) => setHover(p ? { id: d.sky[p.id].exposure_id, n: d.sky[p.id].n, ...pos } : null)}
        />
        {hover && (
          <div
            className="pointer-events-none absolute border border-space-700 bg-space-900 px-2.5 py-1.5 text-xs"
            style={{ left: hover.x + 12, top: hover.y + 12 }}
          >
            <div className="font-mono">{hover.id}</div>
            <div className="text-ink-500">{fmtInt(hover.n)} objects</div>
          </div>
        )}
      </div>
      <p className="mt-2 text-xs text-ink-500">RA increases to the left.</p>
    </div>
  );
}

function Bar({ label, value, frac, color }: { label: ReactNode; value: ReactNode; frac: number; color: string }) {
  return (
    <div>
      <div className="mb-1 flex justify-between text-sm">
        <span style={{ color }}>{label}</span>
        <span className="num text-ink-500">{value}</span>
      </div>
      <div className="h-1 bg-space-800">
        <div className="h-full" style={{ width: `${Math.min(frac, 1) * 100}%`, background: color }} />
      </div>
    </div>
  );
}

function Artefacts({ d }: { d: OverviewData }) {
  const artefacts = Object.entries(d.artefact_classes)
    .filter(([c]) => c !== "clean")
    .sort((a, b) => b[1] - a[1]) as [ArtefactClass, number][];
  const max = Math.max(1, ...artefacts.map(([, n]) => n));
  return (
    <section>
      <SectionHeading title="Flagged as instrument artefacts" />
      <div className="space-y-3.5">
        {artefacts.map(([c, n]) => (
          <Bar key={c} label={ARTEFACT_LABEL[c]} value={fmtInt(n)} frac={n / max} color={ARTEFACT_COLOR[c]} />
        ))}
        {!artefacts.length && <p className="text-sm text-ink-500">No artefact classifier loaded.</p>}
      </div>
      <p className="mt-5 text-xs text-ink-500">
        Artefacts are hidden from the anomaly ranking by default, so it shows unusual sky, not
        detector problems.
      </p>
    </section>
  );
}

function Drift({
  domain,
  runs,
}: {
  domain: NonNullable<OverviewData["domain"]>;
  runs: NonNullable<OverviewData["domain_by_run"]>;
}) {
  const out = 1 - domain.in_domain_share;
  return (
    <section>
      <SectionHeading title="Drift from training data" />
      <div className="mb-5 flex items-baseline gap-3">
        <span className="num text-4xl font-semibold tracking-tight text-gold-400">{(out * 100).toFixed(0)}%</span>
        <span className="text-sm text-ink-500">
          of real objects are unlike anything the models saw in simulation (further than{" "}
          {domain.percentile}% of held-out simulated objects).
        </span>
      </div>
      <div className="space-y-3.5">
        {runs.map((r) => (
          <Bar
            key={r.run_id}
            label={
              <span className="text-ink-300">
                Run {r.run_id} · {r.at.slice(0, 10)}
              </span>
            }
            value={`${((1 - r.in_domain) * 100).toFixed(0)}% of ${fmtInt(r.n)}`}
            frac={1 - r.in_domain}
            color="#f5b544"
          />
        ))}
      </div>
      <p className="mt-5 text-xs text-ink-500">
        The artefact classifier was trained on simulated artefacts and does not transfer to real
        images, so nothing is hidden as an artefact here.
      </p>
    </section>
  );
}

function HowItWorks() {
  const steps = [
    ["Cut", "Every detected source becomes a 64×64 stamp."],
    ["Embed", "A SimCLR encoder, trained without labels, maps each stamp to 256 numbers."],
    ["Score", "Distance to the 10 nearest ordinary objects: far away means unusual."],
    ["Filter", "A second model flags cosmic rays, trails, hot columns and spikes."],
  ];
  return (
    <section>
      <SectionHeading title="How the ranking works" />
      <ol className="space-y-3.5">
        {steps.map(([t, s], i) => (
          <li key={t} className="grid grid-cols-[2rem_5rem_1fr] text-sm">
            <span className="num text-ink-500">0{i + 1}</span>
            <span className="font-medium text-ink-100">{t}</span>
            <span className="text-ink-500">{s}</span>
          </li>
        ))}
      </ol>
      <Link to="/insights" className="mt-5 inline-block text-sm text-cyan-400 hover:underline">
        How well it works →
      </Link>
    </section>
  );
}
