import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Legend } from "../components/Charts";
import ScatterCanvas, { type ScatterPoint } from "../components/ScatterCanvas";
import StampImage from "../components/StampImage";
import { ErrorBox, PageHeader, Segmented, Spinner } from "../components/ui";
import { api } from "../lib/api";
import { ARTEFACT_COLOR, ARTEFACT_LABEL, fmtInt, topLabel } from "../lib/format";

type ColorBy = "pct" | "cls" | "kind";
const KIND_COLOR: Record<string, string> = { galaxy: "#5ad1e6", star: "#f5b544", spike: "#a3e06b", other: "#7d869f" };

function pctRamp(p: number): string {
  // dim blue for ordinary objects -> bright gold for the top 1%
  if (p >= 99) return "rgba(245,181,68,0.95)";
  if (p >= 95) return "rgba(248,203,117,0.8)";
  if (p >= 80) return "rgba(90,209,230,0.55)";
  return "rgba(90,120,180,0.28)";
}

export default function MapPage() {
  const nav = useNavigate();
  const q = useQuery({ queryKey: ["map"], queryFn: api.map, staleTime: Infinity });
  const [colorBy, setColorBy] = useState<ColorBy>("pct");
  const [hover, setHover] = useState<{ i: number; x: number; y: number } | null>(null);

  const points = useMemo<ScatterPoint[]>(() => {
    const d = q.data;
    if (!d) return [];
    const idx = d.gid.map((_, i) => i);
    // draw ordinary points first so rare ones sit on top
    idx.sort((a, b) => d.pct[a] - d.pct[b]);
    return idx.map((i) => ({
      id: i,
      x: d.x[i],
      y: d.y[i],
      r: colorBy === "pct" && d.pct[i] >= 99 ? 3 : 1.8,
      color:
        colorBy === "pct"
          ? pctRamp(d.pct[i])
          : colorBy === "cls"
            ? d.cls[i] === 0
              ? "rgba(90,120,180,0.3)"
              : ARTEFACT_COLOR[d.classes[d.cls[i]]]
            : KIND_COLOR[d.kinds[d.kind[i]]] ?? "#7d869f",
    }));
  }, [q.data, colorBy]);

  const legend =
    colorBy === "pct"
      ? [
          { name: "Top 1%", color: "#f5b544" },
          { name: "Top 5%", color: "#f8cb75" },
          { name: "Top 20%", color: "#5ad1e6" },
          { name: "Ordinary", color: "#5a78b4" },
        ]
      : colorBy === "cls"
        ? (q.data?.classes ?? []).map((c) => ({ name: ARTEFACT_LABEL[c], color: c === "clean" ? "#5a78b4" : ARTEFACT_COLOR[c] }))
        : (q.data?.kinds ?? []).map((k) => ({ name: k, color: KIND_COLOR[k] ?? "#7d869f" }));

  const d = q.data;
  return (
    <>
      <PageHeader
        title="Embedding map"
        subtitle="A 2D UMAP projection of the encoder's embeddings. Nearby points look alike to the model. Scroll to zoom, drag to pan, click a point to open it."
        right={
          <Segmented
            value={colorBy}
            onChange={setColorBy}
            options={[
              { value: "pct", label: "Rarity" },
              { value: "cls", label: "Artefact class" },
              { value: "kind", label: "Star / galaxy" },
            ]}
          />
        }
      />
      {q.isPending && <Spinner label="Loading map" />}
      {q.isError && <ErrorBox error={q.error} />}
      {d && (
        <div className="panel relative overflow-hidden p-3">
          <div className="flex items-center justify-between px-2 pb-2">
            <Legend series={legend} />
            <span className="text-xs text-ink-500">{fmtInt(d.gid.length)} objects</span>
          </div>
          <ScatterCanvas
            points={points}
            height={620}
            highlight={hover?.i ?? null}
            onHover={(p, pos) => setHover(p ? { i: p.id, ...pos } : null)}
            onClick={(p) => nav(`/object/${d.gid[p.id]}`)}
          />
          {hover && (
            <div
              className="pointer-events-none absolute z-10 w-40 rounded-sm border border-space-700 bg-space-900/95 p-2 shadow-2xl"
              style={{ left: Math.min(hover.x + 24, 9999), top: hover.y + 30 }}
            >
              <StampImage gid={d.gid[hover.i]} size={144} className="pixelated w-full rounded-sm" />
              <div className="mt-1.5 flex justify-between text-[11px]">
                <span className="capitalize text-ink-300">{d.kinds[d.kind[hover.i]]}</span>
                <span className="text-gold-300">{topLabel(d.pct[hover.i])}</span>
              </div>
            </div>
          )}
        </div>
      )}
    </>
  );
}
