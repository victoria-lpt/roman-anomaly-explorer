import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { TileGrid } from "../components/CutoutTile";
import { ErrorBox, PageHeader, Segmented, Spinner } from "../components/ui";
import { api, type Kind } from "../lib/api";
import { fmtInt } from "../lib/format";

const PAGE = 48;

export default function Anomalies() {
  const [hideArtefacts, setHideArtefacts] = useState(true);
  const [kind, setKind] = useState<"all" | Kind>("all");
  const [minSnr, setMinSnr] = useState(0);
  const [newOnly, setNewOnly] = useState(false);
  const overview = useQuery({ queryKey: ["overview"], queryFn: api.overview });
  const lastRun = overview.data?.last_run;

  const q = useInfiniteQuery({
    queryKey: ["anomalies", hideArtefacts, kind, minSnr, newOnly],
    queryFn: ({ pageParam }) =>
      api.anomalies({
        limit: PAGE,
        offset: pageParam,
        hide_artefacts: hideArtefacts,
        kind,
        min_snr: minSnr,
        new_only: newOnly,
      }),
    initialPageParam: 0,
    getNextPageParam: (last, pages) => {
      const loaded = pages.reduce((n, p) => n + p.items.length, 0);
      return loaded < last.total ? loaded : undefined;
    },
  });

  const items = q.data?.pages.flatMap((p) => p.items) ?? [];
  const total = q.data?.pages[0]?.total ?? 0;

  return (
    <>
      <PageHeader
        title="Anomalies"
        subtitle="Ranked by distance to the nearest ordinary objects in the encoder's embedding space. The badge shows how rare each object is among everything ingested."
      />
      <div className="panel mb-6 flex flex-wrap items-center gap-x-6 gap-y-3 px-4 py-3">
        {overview.data?.artefact_labels !== false && (
        <label className="flex cursor-pointer items-center gap-2 text-sm text-ink-300">
          <input
            type="checkbox"
            checked={hideArtefacts}
            onChange={(e) => setHideArtefacts(e.target.checked)}
            className="h-4 w-4 accent-cyan-400"
          />
          Hide instrument artefacts
        </label>
        )}
        {lastRun && (
          <label className="flex cursor-pointer items-center gap-2 text-sm text-ink-300">
            <input
              type="checkbox"
              checked={newOnly}
              onChange={(e) => setNewOnly(e.target.checked)}
              className="h-4 w-4 accent-cyan-400"
            />
            New since last run
          </label>
        )}
        <Segmented
          value={kind}
          onChange={setKind}
          options={[
            { value: "all", label: "All" },
            { value: "galaxy", label: "Galaxies" },
            { value: "star", label: "Stars" },
          ]}
        />
        <label className="flex items-center gap-3 text-sm text-ink-300">
          Min SNR
          <input
            type="range"
            min={0}
            max={200}
            step={10}
            value={minSnr}
            onChange={(e) => setMinSnr(Number(e.target.value))}
            className="w-32 accent-cyan-400"
          />
          <span className="num w-8 text-ink-500">{minSnr}</span>
        </label>
        <span className="ml-auto text-sm text-ink-500">
          {q.isSuccess && `${fmtInt(total)} objects`}
        </span>
      </div>

      {q.isPending && <Spinner />}
      {q.isError && <ErrorBox error={q.error} />}
      {q.isSuccess && (
        <TileGrid
          items={items}
          empty="No objects match these filters. Try a lower minimum S/N or another type."
        />
      )}
      {q.hasNextPage && (
        <div className="mt-8 flex justify-center">
          <button
            onClick={() => q.fetchNextPage()}
            disabled={q.isFetchingNextPage}
            className="rounded-lg border border-space-700 px-5 py-2 text-sm text-ink-300 hover:bg-space-850"
          >
            {q.isFetchingNextPage ? "Loading…" : "Load more"}
          </button>
        </div>
      )}
    </>
  );
}
