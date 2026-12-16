import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { api, type MonitorJob } from "../lib/api";
import { fmtInt } from "../lib/format";

const MB_PER_IMAGE = 207;

function when(iso: string): string {
  const d = new Date(iso);
  const mins = (Date.now() - d.getTime()) / 60000;
  const ago =
    mins < 1 ? "just now" : mins < 60 ? `${Math.round(mins)} min ago` : mins < 1440 ? `${Math.round(mins / 60)} h ago` : `${Math.round(mins / 1440)} days ago`;
  return `${ago} · ${d.toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}`;
}

function progressOf(j: MonitorJob): { pct: number; text: string } {
  if (j.phase === "downloading" && j.n_images) {
    const frac = j.total ? j.bytes / j.total : 0;
    const mb = (b: number) => (b / 1e6).toFixed(0);
    return {
      pct: ((j.image - 1 + frac) / j.n_images) * 90,
      text: `Downloading image ${j.image} of ${j.n_images} · ${mb(j.bytes)}${j.total ? ` / ${mb(j.total)}` : ""} MB`,
    };
  }
  if (j.phase === "scoring") return { pct: 95, text: "Scoring the new objects" };
  return { pct: 2, text: "Asking MAST what's new" };
}

export default function MonitorPanel() {
  const qc = useQueryClient();
  const [n, setN] = useState(3);
  const status = useQuery({
    queryKey: ["monitor"],
    queryFn: api.monitor,
    refetchInterval: (q) => (q.state.data?.job?.state === "running" ? 1500 : false),
  });
  const check = useMutation({
    mutationFn: api.monitorCheck,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["monitor"] }),
  });
  const fetchNew = useMutation({
    mutationFn: () => api.monitorFetch(n),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["monitor"] }),
  });

  // When a fetch finishes, reload everything so the new objects show up.
  const prev = useRef<string | undefined>(undefined);
  const jobState = status.data?.job?.state;
  useEffect(() => {
    if (prev.current === "running" && jobState === "done") qc.invalidateQueries();
    prev.current = jobState;
  }, [jobState, qc]);

  const s = status.data;
  if (!s?.enabled) return null;
  const job = s.job;
  const running = job?.state === "running";
  const last = s.last_download;
  const checked = check.data ?? s.last_check;
  const mbps = s.max_mbps;
  const minutes = mbps ? Math.ceil((n * MB_PER_IMAGE * 8) / mbps / 60) : null;

  return (
    <section className="panel mt-6 p-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <h2 className="font-semibold">New data from MAST</h2>
          <p className="mt-1 text-sm text-ink-500">
            {last ? (
              <>
                Last download {when(last.at)} · {last.images.length} image
                {last.images.length === 1 ? "" : "s"} · {fmtInt(last.cutouts)} objects
              </>
            ) : (
              "Nothing downloaded yet."
            )}
          </p>
          {last && (
            <ul className="mt-2 space-y-0.5 text-xs">
              {last.images.map((im) => (
                <li key={im.name} className="flex flex-wrap gap-x-2">
                  <span className="font-mono text-ink-300">{im.name}</span>
                  <span className="text-ink-500">
                    program {im.program} · {im.detector}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => check.mutate()}
            disabled={check.isPending || running}
            className="rounded-lg border border-space-700 px-3 py-2 text-sm text-ink-300 hover:bg-space-850 disabled:opacity-50"
          >
            {check.isPending ? "Checking…" : "Check for new data"}
          </button>
          <select
            value={n}
            onChange={(e) => setN(Number(e.target.value))}
            disabled={running}
            className="rounded-lg border border-space-700 bg-space-900 px-2 py-2 text-sm text-ink-300"
            aria-label="Images to fetch"
          >
            {[1, 2, 3, 5].map((k) => (
              <option key={k} value={k}>
                {k} image{k === 1 ? "" : "s"}
              </option>
            ))}
          </select>
          <button
            onClick={() => fetchNew.mutate()}
            disabled={running || fetchNew.isPending}
            className="rounded-lg bg-cyan-400 px-3 py-2 text-sm font-semibold text-space-950 hover:bg-cyan-300 disabled:opacity-50"
          >
            Fetch
          </button>
        </div>
      </div>

      <p className="mt-3 text-xs text-ink-500">
        {checked ? (
          <>
            <span className="text-ink-300">{fmtInt(checked.new)} new images</span> in MAST since{" "}
            {checked.since} · checked {when(checked.checked_at)}
          </>
        ) : (
          "Not checked yet."
        )}{" "}
        · Fetching {n} downloads about {fmtInt(n * MB_PER_IMAGE)} MB
        {minutes ? ` (~${minutes} min at ${mbps} Mbit/s)` : ""}.
      </p>
      {check.isError && <p className="mt-2 text-xs text-rose-400">{String(check.error)}</p>}
      {fetchNew.isError && <p className="mt-2 text-xs text-rose-400">{String(fetchNew.error)}</p>}

      {job && running && (
        <div className="mt-4">
          <div className="mb-1 flex justify-between text-xs text-ink-300">
            <span>{progressOf(job).text}</span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-space-800">
            <div
              className="h-full rounded-full bg-cyan-400 transition-all duration-700"
              style={{ width: `${progressOf(job).pct}%` }}
            />
          </div>
        </div>
      )}
      {job?.state === "done" && job.summary && (
        <p className="mt-3 text-xs text-cyan-400">
          {job.summary.processed.length
            ? `Added ${fmtInt(job.summary.cutouts)} objects from ${job.summary.processed.length} images.`
            : "Nothing new to fetch."}
        </p>
      )}
      {job?.state === "error" && <p className="mt-3 text-xs text-rose-400">Fetch failed: {job.error}</p>}
    </section>
  );
}
