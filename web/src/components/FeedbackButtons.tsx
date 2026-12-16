import { useMutation, useQueryClient } from "@tanstack/react-query";
import { api, type FeedbackLabel } from "../lib/api";
import { FEEDBACK_LABEL } from "../lib/format";

const ORDER: FeedbackLabel[] = ["interesting", "normal", "artefact", "uncertain"];

export default function FeedbackButtons({ gid, value }: { gid: number; value: FeedbackLabel | null }) {
  const qc = useQueryClient();
  const m = useMutation({
    mutationFn: (label: FeedbackLabel | null) => api.setFeedback(gid, label),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["object", gid] });
      qc.invalidateQueries({ queryKey: ["anomalies"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
    },
  });
  const current = m.isPending ? (m.variables ?? null) : value;
  return (
    <div className="flex flex-wrap gap-2">
      {ORDER.map((label) => {
        const active = current === label;
        return (
          <button
            key={label}
            disabled={m.isPending}
            onClick={() => m.mutate(active ? null : label)}
            className={`rounded-sm border px-3 py-1.5 text-sm transition ${
              active
                ? "border-gold-400 bg-gold-400 font-medium text-space-950"
                : "border-space-700 text-ink-300 hover:border-space-600 hover:bg-space-850"
            }`}
          >
            {FEEDBACK_LABEL[label]}
          </button>
        );
      })}
    </div>
  );
}
