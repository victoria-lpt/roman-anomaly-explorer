import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { TileGrid } from "../components/CutoutTile";
import FeedbackButtons from "../components/FeedbackButtons";
import FullImage from "../components/FullImage";
import { ArtefactBadge, ErrorBox, PctBadge, ProbBars, Segmented, Spinner } from "../components/ui";
import { api, type Stretch } from "../lib/api";

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-4 border-b border-space-800 py-2 text-sm last:border-0">
      <span className="text-ink-500">{k}</span>
      <span className="num text-right text-ink-300">{v}</span>
    </div>
  );
}

export default function ObjectPage() {
  const gid = Number(useParams().gid);
  const [stretch, setStretch] = useState<Stretch>("asinh");
  const obj = useQuery({ queryKey: ["object", gid], queryFn: () => api.object(gid) });
  const sim = useQuery({ queryKey: ["similar", gid], queryFn: () => api.similar(gid, 18) });

  if (obj.isPending) return <Spinner />;
  if (obj.isError) return <ErrorBox error={obj.error} />;
  const o = obj.data;

  return (
    <>
      <div className="mb-6 flex items-center gap-3 text-sm text-ink-500">
        <Link to="/anomalies" className="hover:text-ink-300">
          ← Anomalies
        </Link>
        <span>/</span>
        <span className="font-mono text-ink-300">object {gid}</span>
      </div>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,460px)_1fr]">
        <div className="panel p-4">
          <img
            src={api.imageUrl(gid, stretch, 448)}
            alt={`Cutout ${gid}`}
            className="pixelated aspect-square w-full rounded-xl"
          />
          <div className="mt-4 flex items-center justify-between">
            <Segmented
              value={stretch}
              onChange={setStretch}
              options={[
                { value: "asinh", label: "asinh" },
                { value: "linear", label: "linear" },
                { value: "log", label: "log" },
              ]}
            />
            <span className="text-xs text-ink-500">7″ × 7″ · 0.11″/px</span>
          </div>
        </div>
        <div className="space-y-4">
          <div className="panel p-5">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="mr-2 text-xl font-semibold capitalize">{o.kind}</h1>
              <PctBadge pct={o.anomaly_pct} />
              <ArtefactBadge cls={o.artefact_class} prob={o.artefact_prob} />
            </div>
            {o.in_domain === false && (
              <p className="mt-2 text-sm text-gold-400">
                Unlike anything in the simulated training data, so treat the model's view with care.
              </p>
            )}
            <p className="mt-2 text-sm text-ink-500">
              More unusual than {Math.min(o.anomaly_pct, 99.99).toFixed(2)}% of all ingested objects.
            </p>
            <div className="mt-5">
              <div className="mb-2 text-xs uppercase tracking-wider text-ink-500">Your verdict</div>
              <FeedbackButtons gid={gid} value={o.feedback} />
            </div>
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            <div className="panel p-5">
              <div className="mb-2 text-xs uppercase tracking-wider text-ink-500">Measurements</div>
              <Row k="RA, Dec" v={`${o.ra.toFixed(5)}°, ${o.dec.toFixed(5)}°`} />
              <Row k="Signal-to-noise" v={o.snr.toFixed(1)} />
              <Row k="Area" v={`${Math.round(o.area)} px`} />
              <Row k="Ellipticity" v={o.ellipticity.toFixed(2)} />
              <Row k="Exposure" v={<span className="font-mono text-xs">{o.exposure_id}</span>} />
              <Row k="Detector position" v={`${o.x.toFixed(0)}, ${o.y.toFixed(0)}`} />
              {o.split !== "real" && <Row k="Simulation truth" v={o.truth_type} />}
            </div>
            <div className="panel p-5">
              <div className="mb-3 text-xs uppercase tracking-wider text-ink-500">Artefact classifier</div>
              {o.artefact_probs ? <ProbBars probs={o.artefact_probs} /> : <p className="text-sm text-ink-500">Not loaded.</p>}
              {o.split === "real" && o.artefact_probs && (
                <p className="mt-3 text-xs text-ink-500">
                  Trained on simulated artefacts; not reliable on real images yet.
                </p>
              )}
              <div className="mt-5 text-xs text-ink-500">
                Anomaly score <span className="num text-ink-300">{o.anomaly_score.toFixed(4)}</span>{" "}
                (mean cosine distance to the 10 nearest {o.split === "real" ? "real" : "training"}{" "}
                objects)
              </div>
            </div>
          </div>
        </div>
      </div>
      {o.has_preview && <WhereInImage exposureId={o.exposure_id} gid={gid} x={o.x} y={o.y} />}
      <section className="mt-10">
        <div className="mb-3 flex items-baseline justify-between">
          <h2 className="text-lg font-semibold">Looks similar</h2>
          <Link to={`/try?gid=${gid}`} className="text-sm text-cyan-400 hover:underline">
            Experiment with this object →
          </Link>
        </div>
        {sim.isPending && <Spinner />}
        {sim.isError && <ErrorBox error={sim.error} />}
        {sim.isSuccess && <TileGrid items={sim.data.items} size={128} />}
      </section>
    </>
  );
}

function WhereInImage({ exposureId, gid, x, y }: { exposureId: string; gid: number; x: number; y: number }) {
  const q = useQuery({ queryKey: ["exposure", exposureId], queryFn: () => api.exposure(exposureId) });
  if (!q.data?.preview) return null;
  return (
    <section className="mt-10">
      <div className="mb-3 flex items-baseline justify-between">
        <h2 className="text-lg font-semibold">Where it is in the full image</h2>
        <Link to={`/images/${exposureId}?gid=${gid}`} className="text-sm text-cyan-400 hover:underline">
          Open full image →
        </Link>
      </div>
      <Link to={`/images/${exposureId}?gid=${gid}`} className="panel block max-w-xl overflow-hidden p-2">
        <FullImage
          src={api.previewUrl(exposureId)}
          meta={q.data.preview}
          markers={[{ gid, x, y, kind: "focus" }]}
        />
      </Link>
      <p className="mt-2 font-mono text-xs text-ink-500">{exposureId}</p>
    </section>
  );
}
