import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { ErrorBox, PageHeader, Spinner } from "../components/ui";
import { api } from "../lib/api";
import { fmtInt } from "../lib/format";

export default function ImagesPage() {
  const q = useQuery({ queryKey: ["exposures"], queryFn: api.exposures });
  if (q.isPending) return <Spinner />;
  if (q.isError) return <ErrorBox error={q.error} />;
  const items = q.data.items;
  const withPreview = items.filter((e) => e.preview);

  return (
    <>
      <PageHeader
        title="Full images"
        subtitle="Every detector image the objects were cut from. Open one to see where its most unusual objects sit."
      />
      {withPreview.length === 0 ? (
        <p className="panel px-5 py-8 text-center text-sm text-ink-500">
          No full images for this catalog. They are kept for real Roman images fetched from MAST.
        </p>
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {withPreview.map((e) => (
            <Link
              key={e.exposure_id}
              to={`/images/${e.exposure_id}`}
              className="panel group overflow-hidden transition hover:border-cyan-400/60"
            >
              <img
                src={api.previewUrl(e.exposure_id)}
                alt={e.exposure_id}
                loading="lazy"
                className="aspect-square w-full object-cover transition duration-300 group-hover:scale-[1.02]"
              />
              <div className="space-y-1 p-4">
                <div className="truncate font-mono text-xs text-ink-300">{e.exposure_id}</div>
                <div className="flex flex-wrap justify-between gap-2 text-xs text-ink-500">
                  <span>
                    {e.program ? `Program ${e.program} · ` : ""}
                    {e.detector}
                  </span>
                  <span>
                    {fmtInt(e.n)} objects · {e.n_top1} in top 1%
                  </span>
                </div>
                {e.ingested_at && (
                  <div className="text-xs text-ink-500">
                    Downloaded {new Date(e.ingested_at).toLocaleString()}
                    {e.run_id ? ` · run ${e.run_id}` : ""}
                  </div>
                )}
              </div>
            </Link>
          ))}
        </div>
      )}
    </>
  );
}
