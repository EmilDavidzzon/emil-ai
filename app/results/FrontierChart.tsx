// Cost vs. quality for each routing strategy. Server-rendered SVG.
// x = cost relative to always-Opus, y = share of answers judged as good as Opus.
// Single-model baselines are squares in their tier color; routers are ink circles.
// Every point is direct-labeled, so identity never relies on color alone.

export interface Strategy {
  key: string;
  name: string;
  cost_rel: number;
  cost_rel_ci?: [number, number];
  quality: number;
  quality_ci?: [number, number];
  mix?: Record<string, number>;
}

const BASELINE_COLOR: Record<string, string> = {
  always_haiku: "var(--color-haiku)",
  always_sonnet: "var(--color-sonnet)",
  always_opus: "var(--color-opus)",
};

export function FrontierChart({ strategies }: { strategies: Strategy[] }) {
  const W = 720;
  const H = 420;
  const m = { top: 20, right: 30, bottom: 52, left: 56 };
  const iw = W - m.left - m.right;
  const ih = H - m.top - m.bottom;

  const minQ = Math.max(0, Math.floor(Math.min(...strategies.map((s) => s.quality_ci?.[0] ?? s.quality)) * 10) / 10 - 0.05);
  const x = (v: number) => m.left + (v / 1.05) * iw;
  const y = (v: number) => m.top + ih - ((v - minQ) / (1 - minQ + 0.02)) * ih;

  const xTicks = [0, 0.25, 0.5, 0.75, 1];
  const yTicks: number[] = [];
  for (let t = Math.ceil(minQ * 10) / 10; t <= 1.0001; t += 0.1) yTicks.push(Math.round(t * 10) / 10);

  const labels = placeLabels(
    strategies.map((s) => ({ key: s.key, text: s.name, px: x(s.cost_rel), py: y(s.quality) })),
    { left: m.left, right: W - m.right, top: m.top, bottom: m.top + ih },
  );

  return (
    <figure>
      <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-labelledby="frontier-title">
        <title id="frontier-title">Answer quality against cost for each routing strategy</title>

        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line x1={m.left} x2={W - m.right} y1={y(t)} y2={y(t)} stroke="var(--color-rule)" strokeWidth={1} />
            <text x={m.left - 10} y={y(t)} dy="0.32em" textAnchor="end" fontSize={12} fill="var(--color-muted)">
              {Math.round(t * 100)}%
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={`x${t}`} x={x(t)} y={H - m.bottom + 22} textAnchor="middle" fontSize={12} fill="var(--color-muted)">
            {Math.round(t * 100)}%
          </text>
        ))}
        <text x={m.left + iw / 2} y={H - 8} textAnchor="middle" fontSize={12} fill="var(--color-muted)">
          Cost, as a share of always using Opus
        </text>
        <text
          transform={`translate(14 ${m.top + ih / 2}) rotate(-90)`}
          textAnchor="middle"
          fontSize={12}
          fill="var(--color-muted)"
        >
          Answers as good as Opus
        </text>

        {strategies.map((s) => {
          const cx = x(s.cost_rel);
          const cy = y(s.quality);
          const color = BASELINE_COLOR[s.key];
          const tip = `${s.name}: ${Math.round(s.quality * 100)}% as good as Opus at ${Math.round(s.cost_rel * 100)}% of the cost`;
          const label = labels.get(s.key)!;
          return (
            <g key={s.key}>
              {s.quality_ci && (
                <line x1={cx} x2={cx} y1={y(s.quality_ci[0])} y2={y(s.quality_ci[1])} stroke="var(--color-ink)" strokeOpacity={0.35} strokeWidth={2} />
              )}
              {s.cost_rel_ci && (
                <line x1={x(s.cost_rel_ci[0])} x2={x(s.cost_rel_ci[1])} y1={cy} y2={cy} stroke="var(--color-ink)" strokeOpacity={0.35} strokeWidth={2} />
              )}
              {color ? (
                <rect x={cx - 6} y={cy - 6} width={12} height={12} rx={2} fill={color} stroke="var(--color-surface)" strokeWidth={2} />
              ) : (
                <circle cx={cx} cy={cy} r={6.5} fill="var(--color-ink)" stroke="var(--color-surface)" strokeWidth={2} />
              )}
              {/* Larger invisible hit target for the native tooltip. */}
              <circle cx={cx} cy={cy} r={16} fill="transparent">
                <title>{tip}</title>
              </circle>
              {label.leader && (
                <line x1={cx} y1={cy} x2={label.anchorX} y2={label.y} stroke="var(--color-muted)" strokeOpacity={0.5} strokeWidth={1} />
              )}
              <text x={label.x} y={label.y} dy="0.32em" textAnchor={label.anchor} fontSize={13} fill="var(--color-ink)">
                {s.name}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption className="mt-2 text-sm text-muted">
        Up and to the left is better. Squares are single models, circles are routers. Bars show 95% bootstrap
        intervals.
      </figcaption>
    </figure>
  );
}

interface LabelIn {
  key: string;
  text: string;
  px: number;
  py: number;
}
interface LabelOut {
  x: number;
  y: number;
  anchor: "start" | "end";
  anchorX: number;
  leader: boolean;
}

// Greedy label placement: try right of the point, then left, then shift up or
// down in 16px steps until the label box clears every label and point placed so far.
function placeLabels(items: LabelIn[], bounds: { left: number; right: number; top: number; bottom: number }) {
  const placed: { x0: number; x1: number; y0: number; y1: number }[] = items.map((p) => ({
    x0: p.px - 8,
    x1: p.px + 8,
    y0: p.py - 8,
    y1: p.py + 8,
  }));
  const out = new Map<string, LabelOut>();
  const hits = (b: { x0: number; x1: number; y0: number; y1: number }) =>
    placed.some((o) => b.x0 < o.x1 && b.x1 > o.x0 && b.y0 < o.y1 && b.y1 > o.y0);

  // Place labels for points nearest the top first so the frontier reads cleanly.
  for (const p of [...items].sort((a, b) => a.py - b.py)) {
    const w = p.text.length * 7.4;
    const h = 16;
    let chosen: LabelOut | null = null;
    for (const dy of [0, -16, 16, -32, 32, -48, 48]) {
      for (const side of ["right", "left"] as const) {
        const ly = p.py + dy;
        const x0 = side === "right" ? p.px + 12 : p.px - 12 - w;
        const box = { x0, x1: x0 + w, y0: ly - h / 2, y1: ly + h / 2 };
        if (box.x0 < bounds.left || box.x1 > bounds.right + 20 || box.y0 < bounds.top - 10 || box.y1 > bounds.bottom) continue;
        if (hits(box)) continue;
        chosen = {
          x: side === "right" ? p.px + 12 : p.px - 12,
          y: ly,
          anchor: side === "right" ? "start" : "end",
          anchorX: side === "right" ? p.px + 10 : p.px - 10,
          leader: dy !== 0,
        };
        placed.push(box);
        break;
      }
      if (chosen) break;
    }
    out.set(p.key, chosen ?? { x: p.px + 12, y: p.py, anchor: "start", anchorX: p.px, leader: false });
  }
  return out;
}
