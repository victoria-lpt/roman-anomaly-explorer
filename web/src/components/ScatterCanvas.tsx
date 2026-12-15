import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export interface ScatterPoint {
  x: number;
  y: number;
  color: string;
  r?: number;
  id: number;
}

interface View {
  cx: number;
  cy: number;
  scale: number; // pixels per data unit
}

// Fast canvas scatter for tens of thousands of points, with wheel zoom, drag pan, hover and
// click. Hover uses a coarse grid index so lookups stay O(1) regardless of point count.
export default function ScatterCanvas({
  points,
  height = 560,
  onHover,
  onClick,
  highlight,
  flipY = false,
  invertX = false,
}: {
  points: ScatterPoint[];
  height?: number;
  onHover?: (p: ScatterPoint | null, pos: { x: number; y: number }) => void;
  onClick?: (p: ScatterPoint) => void;
  highlight?: number | null;
  flipY?: boolean;
  invertX?: boolean;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(800);
  const [view, setView] = useState<View | null>(null);
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const hovered = useRef<ScatterPoint | null>(null);

  const bounds = useMemo(() => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of points) {
      if (p.x < x0) x0 = p.x;
      if (p.x > x1) x1 = p.x;
      if (p.y < y0) y0 = p.y;
      if (p.y > y1) y1 = p.y;
    }
    return { x0, x1, y0, y1 };
  }, [points]);

  // Callback ref so the observer attaches whenever the wrapper mounts, not only on first render.
  const observeWrap = useCallback((el: HTMLDivElement | null) => {
    if (!el) return;
    setWidth(el.clientWidth);
    const ro = new ResizeObserver(([e]) => setWidth(e.contentRect.width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // fit view when data or size changes
  useEffect(() => {
    if (!points.length || !Number.isFinite(bounds.x0)) return;
    const pad = 0.06;
    const sx = (width * (1 - 2 * pad)) / Math.max(bounds.x1 - bounds.x0, 1e-9);
    const sy = (height * (1 - 2 * pad)) / Math.max(bounds.y1 - bounds.y0, 1e-9);
    setView({ cx: (bounds.x0 + bounds.x1) / 2, cy: (bounds.y0 + bounds.y1) / 2, scale: Math.min(sx, sy) });
  }, [bounds, width, height, points.length]);

  const toScreen = (v: View, x: number, y: number) => ({
    sx: width / 2 + (invertX ? -1 : 1) * (x - v.cx) * v.scale,
    sy: height / 2 + (flipY ? -1 : 1) * (y - v.cy) * v.scale,
  });

  // draw
  useEffect(() => {
    const c = canvas.current;
    if (!c || !view) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = width * dpr;
    c.height = height * dpr;
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    for (const p of points) {
      const { sx, sy } = toScreen(view, p.x, p.y);
      if (sx < -5 || sy < -5 || sx > width + 5 || sy > height + 5) continue;
      ctx.fillStyle = p.color;
      const r = p.r ?? 1.6;
      ctx.fillRect(sx - r / 2, sy - r / 2, r, r);
    }
    if (highlight != null) {
      const p = points.find((q) => q.id === highlight);
      if (p) {
        const { sx, sy } = toScreen(view, p.x, p.y);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(sx, sy, 7, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [points, view, width, height, highlight, flipY, invertX]);

  // grid index in data space for hover lookup
  const grid = useMemo(() => {
    const cells = new Map<string, ScatterPoint[]>();
    const size = Math.max(bounds.x1 - bounds.x0, bounds.y1 - bounds.y0) / 200 || 1;
    for (const p of points) {
      const k = `${Math.floor(p.x / size)},${Math.floor(p.y / size)}`;
      const arr = cells.get(k);
      if (arr) arr.push(p);
      else cells.set(k, [p]);
    }
    return { cells, size };
  }, [points, bounds]);

  function nearest(mx: number, my: number): ScatterPoint | null {
    if (!view) return null;
    const dx = ((mx - width / 2) / view.scale) * (invertX ? -1 : 1) + view.cx;
    const dy = ((my - height / 2) / view.scale) * (flipY ? -1 : 1) + view.cy;
    const radius = 8 / view.scale;
    const span = Math.ceil(radius / grid.size);
    const gx = Math.floor(dx / grid.size), gy = Math.floor(dy / grid.size);
    let best: ScatterPoint | null = null;
    let bestD = radius * radius;
    for (let i = -span; i <= span; i++)
      for (let j = -span; j <= span; j++)
        for (const p of grid.cells.get(`${gx + i},${gy + j}`) ?? []) {
          const d = (p.x - dx) ** 2 + (p.y - dy) ** 2;
          if (d < bestD) {
            bestD = d;
            best = p;
          }
        }
    return best;
  }

  const local = (e: React.MouseEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  return (
    <div ref={observeWrap} className="relative w-full select-none" style={{ height }}>
      <canvas
        ref={canvas}
        style={{ width, height, cursor: drag.current ? "grabbing" : hovered.current ? "pointer" : "grab" }}
        onWheel={(e) => {
          if (!view) return;
          const { x, y } = local(e);
          const f = Math.exp(-e.deltaY * 0.0015);
          const dx = ((x - width / 2) / view.scale) * (invertX ? -1 : 1);
          const dy = ((y - height / 2) / view.scale) * (flipY ? -1 : 1);
          setView({ cx: view.cx + dx * (1 - 1 / f), cy: view.cy + dy * (1 - 1 / f), scale: view.scale * f });
        }}
        onMouseDown={(e) => {
          drag.current = { ...local(e), moved: false };
        }}
        onMouseMove={(e) => {
          const pos = local(e);
          if (drag.current && view) {
            const ddx = pos.x - drag.current.x, ddy = pos.y - drag.current.y;
            if (Math.abs(ddx) + Math.abs(ddy) > 2) drag.current.moved = true;
            setView({
              ...view,
              cx: view.cx - (ddx / view.scale) * (invertX ? -1 : 1),
              cy: view.cy - (ddy / view.scale) * (flipY ? -1 : 1),
            });
            drag.current = { ...pos, moved: drag.current.moved };
            return;
          }
          const p = nearest(pos.x, pos.y);
          if (p !== hovered.current) {
            hovered.current = p;
            onHover?.(p, pos);
          } else if (p) onHover?.(p, pos);
        }}
        onMouseUp={(e) => {
          const wasDrag = drag.current?.moved;
          drag.current = null;
          if (!wasDrag) {
            const p = nearest(local(e).x, local(e).y);
            if (p) onClick?.(p);
          }
        }}
        onMouseLeave={() => {
          drag.current = null;
          hovered.current = null;
          onHover?.(null, { x: 0, y: 0 });
        }}
      />
    </div>
  );
}
