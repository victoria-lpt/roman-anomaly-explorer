// Small dependency-free SVG charts for the insights page.

export interface Series {
  name: string;
  color: string;
  points: { x: number; y: number }[];
}

export function LineChart({
  series,
  height = 220,
  xLabel,
  yLabel,
  logX = false,
}: {
  series: Series[];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  logX?: boolean;
}) {
  const W = 520, H = height, L = 42, R = 12, T = 12, B = 34;
  const xs = series.flatMap((s) => s.points.map((p) => p.x));
  if (!xs.length) return null;
  const tx = (v: number) => (logX ? Math.log10(v) : v);
  const x0 = tx(Math.min(...xs)), x1 = tx(Math.max(...xs));
  const sx = (v: number) => L + ((tx(v) - x0) / (x1 - x0 || 1)) * (W - L - R);
  const sy = (v: number) => T + (1 - v) * (H - T - B);
  const ticksX = logX ? [2, 5, 10, 20, 50, 100].filter((v) => tx(v) >= x0 - 1e-9 && tx(v) <= x1 + 1e-9) : [];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
      {[0, 0.25, 0.5, 0.75, 1].map((v) => (
        <g key={v}>
          <line x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} stroke="#1d2540" />
          <text x={L - 8} y={sy(v) + 3} textAnchor="end" fontSize="10" fill="#7d869f">
            {Math.round(v * 100)}%
          </text>
        </g>
      ))}
      {ticksX.map((v) => (
        <text key={v} x={sx(v)} y={H - B + 14} textAnchor="middle" fontSize="10" fill="#7d869f">
          {v}σ
        </text>
      ))}
      {series.map((s) => (
        <g key={s.name}>
          <polyline
            fill="none"
            stroke={s.color}
            strokeWidth="2"
            strokeLinejoin="round"
            points={s.points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")}
          />
          {s.points.map((p, i) => (
            <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r="2.5" fill={s.color} />
          ))}
        </g>
      ))}
      {xLabel && (
        <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle" fontSize="10" fill="#7d869f">
          {xLabel}
        </text>
      )}
      {yLabel && (
        <text x={10} y={T + 4} fontSize="10" fill="#7d869f">
          {yLabel}
        </text>
      )}
    </svg>
  );
}

export function Legend({ series }: { series: { name: string; color: string }[] }) {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-ink-300">
      {series.map((s) => (
        <span key={s.name} className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full" style={{ background: s.color }} />
          {s.name}
        </span>
      ))}
    </div>
  );
}

export function HBar({ value, max = 1, color }: { value: number; max?: number; color: string }) {
  return (
    <div className="h-2 w-full overflow-hidden rounded-full bg-space-800">
      <div className="h-full rounded-full" style={{ width: `${(value / max) * 100}%`, background: color }} />
    </div>
  );
}
