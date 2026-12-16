import { Link } from "react-router-dom";
import { api, type ObjectSummary } from "../lib/api";
import { FEEDBACK_LABEL } from "../lib/format";
import { ArtefactBadge, PctBadge } from "./ui";

export default function CutoutTile({ obj, size = 160 }: { obj: ObjectSummary; size?: number }) {
  return (
    <Link
      to={`/object/${obj.gid}`}
      className="group relative block overflow-hidden rounded-xl border border-space-700/70 bg-space-950 transition hover:border-cyan-400/60 hover:shadow-[0_0_0_1px_rgba(90,209,230,0.25),0_8px_30px_-10px_rgba(90,209,230,0.35)]"
    >
      <img
        src={api.imageUrl(obj.gid, "asinh", size)}
        alt={`Cutout ${obj.gid}`}
        loading="lazy"
        width={size}
        height={size}
        className="pixelated aspect-square w-full transition duration-300 group-hover:scale-[1.04]"
      />
      <div className="pointer-events-none absolute inset-x-1.5 top-1.5 flex flex-wrap gap-1">
        {obj.is_new && (
          <span className="rounded-md bg-cyan-400 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-space-950">
            new
          </span>
        )}
        <PctBadge pct={obj.anomaly_pct} />
        <ArtefactBadge cls={obj.artefact_class} prob={obj.artefact_prob} />
      </div>
      <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-center justify-between bg-gradient-to-t from-space-950/95 to-transparent px-2 pb-1.5 pt-5 text-[11px] text-ink-300">
        <span className="capitalize">{obj.kind}</span>
        {obj.similarity !== undefined ? (
          <span className="num">{(obj.similarity * 100).toFixed(0)}% similar</span>
        ) : (
          <span className="num">SNR {Math.round(obj.snr)}</span>
        )}
      </div>
      {obj.feedback && (
        <span className="absolute right-1.5 top-1.5 rounded-md bg-gold-400 px-1.5 py-0.5 text-[10px] font-semibold text-space-950">
          {FEEDBACK_LABEL[obj.feedback]}
        </span>
      )}
    </Link>
  );
}

export function TileGrid({
  items,
  size,
  empty = "Nothing to show.",
}: {
  items: ObjectSummary[];
  size?: number;
  empty?: string;
}) {
  if (!items.length) {
    return <p className="panel px-5 py-8 text-center text-sm text-ink-500">{empty}</p>;
  }
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
      {items.map((o) => (
        <CutoutTile key={o.gid} obj={o} size={size} />
      ))}
    </div>
  );
}
