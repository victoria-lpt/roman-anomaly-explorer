import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import FullImage, { type Marker } from "../components/FullImage";
import { ErrorBox, Segmented, Spinner } from "../components/ui";
import { api } from "../lib/api";
import { fmtInt } from "../lib/format";

export default function ImagePage() {
  const id = useParams().id ?? "";
  const [params] = useSearchParams();
  const focus = params.get("gid") ? Number(params.get("gid")) : null;
  const nav = useNavigate();
  const [show, setShow] = useState<"top" | "all" | "none">("top");
  const [zoom, setZoom] = useState<"fit" | "full">("fit");
  const q = useQuery({ queryKey: ["exposure", id], queryFn: () => api.exposure(id) });

  const markers = useMemo<Marker[]>(() => {
    if (!q.data) return [];
    const o = q.data.objects;
    const out: Marker[] = [];
    for (let i = 0; i < o.gid.length; i++) {
      if (o.gid[i] === focus) continue;
      if (show === "all") out.push({ gid: o.gid[i], x: o.x[i], y: o.y[i], kind: "dot" });
      if (show !== "none" && o.pct[i] >= 99)
        out.push({ gid: o.gid[i], x: o.x[i], y: o.y[i], kind: "top" });
    }
    const f = focus !== null ? o.gid.indexOf(focus) : -1;
    if (f >= 0) out.push({ gid: focus as number, x: o.x[f], y: o.y[f], kind: "focus" });
    return out;
  }, [q.data, show, focus]);

  if (q.isPending) return <Spinner />;
  if (q.isError) return <ErrorBox error={q.error} />;
  const e = q.data;
  const nTop = e.objects.pct.filter((p) => p >= 99).length;

  return (
    <>
      <div className="mb-4 flex items-center gap-3 text-sm text-ink-500">
        <Link to="/images" className="hover:text-ink-300">
          ← Full images
        </Link>
        <span>/</span>
        <span className="truncate font-mono text-ink-300">{e.exposure_id}</span>
      </div>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-ink-500">
          {e.program && `Program ${e.program} · `}
          {e.detector} · {fmtInt(e.objects.gid.length)} objects · {nTop} in the top 1%
          {e.ingested_at && ` · downloaded ${new Date(e.ingested_at).toLocaleString()}`}
        </p>
        <div className="flex flex-wrap gap-2">
          <Segmented
            value={show}
            onChange={setShow}
            options={[
              { value: "top", label: "Top 1%" },
              { value: "all", label: "All detections" },
              { value: "none", label: "None" },
            ]}
          />
          <Segmented
            value={zoom}
            onChange={setZoom}
            options={[
              { value: "fit", label: "Fit" },
              { value: "full", label: "Full size" },
            ]}
          />
        </div>
      </div>
      {!e.preview ? (
        <p className="panel px-5 py-8 text-center text-sm text-ink-500">No full image stored for this one.</p>
      ) : (
        <div className="panel overflow-auto p-2">
          <FullImage
            src={api.previewUrl(e.exposure_id)}
            meta={e.preview}
            markers={markers}
            onMarker={(gid) => nav(`/object/${gid}`)}
            className={zoom === "full" ? "" : "mx-auto max-w-[1100px]"}
          />
        </div>
      )}
      <p className="mt-3 text-xs text-ink-500">
        Gold rings: the most unusual 1% of objects (click to open). Preview
        {e.preview?.source === "mast" ? " from MAST" : ""}, downsampled from 4088 × 4088 pixels; north is
        not necessarily up.
      </p>
    </>
  );
}
