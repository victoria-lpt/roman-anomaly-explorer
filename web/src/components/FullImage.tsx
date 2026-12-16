import type { PreviewMeta } from "../lib/api";

export interface Marker {
  gid: number;
  x: number;
  y: number;
  kind: "top" | "dot" | "focus";
}

/** Position of detector pixel (x, y) on the preview, in percent (origin drawn at the bottom). */
export function toPreview(meta: PreviewMeta, x: number, y: number): { left: number; top: number } {
  const [h, w] = meta.src_shape;
  return { left: ((x + 0.5) / w) * 100, top: (1 - (y + 0.5) / h) * 100 };
}

export default function FullImage({
  src,
  meta,
  markers = [],
  onMarker,
  className = "",
}: {
  src: string;
  meta: PreviewMeta;
  markers?: Marker[];
  onMarker?: (gid: number) => void;
  className?: string;
}) {
  return (
    <div className={`relative select-none ${className}`}>
      <img src={src} alt="Full detector image" className="block h-auto w-full" draggable={false} />
      {markers.map((m) => {
        const p = toPreview(meta, m.x, m.y);
        const style = { left: `${p.left}%`, top: `${p.top}%` };
        if (m.kind === "dot")
          return (
            <span
              key={m.gid}
              className="pointer-events-none absolute h-1 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-cyan-400/70"
              style={style}
            />
          );
        const ring = `absolute -translate-x-1/2 -translate-y-1/2 rounded-full border-2 ${
          m.kind === "focus"
            ? "h-7 w-7 border-cyan-400 shadow-[0_0_0_3px_rgba(11,15,28,0.7)]"
            : "h-4 w-4 border-gold-400 shadow-[0_0_0_2px_rgba(11,15,28,0.6)]"
        }`;
        if (!onMarker) return <span key={m.gid} className={`pointer-events-none ${ring}`} style={style} />;
        return (
          <button
            key={m.gid}
            type="button"
            title={`Object ${m.gid}`}
            onClick={() => onMarker(m.gid)}
            className={`${ring} transition hover:scale-125`}
            style={style}
          />
        );
      })}
    </div>
  );
}
