import { MODELS, type Tier } from "@/lib/models";

const STYLES: Record<Tier, { on: string; text: string }> = {
  0: { on: "bg-haiku text-white border-haiku", text: "text-haiku" },
  1: { on: "bg-sonnet text-white border-sonnet", text: "text-sonnet" },
  2: { on: "bg-opus text-white border-opus", text: "text-opus" },
};

/** Three-step ladder showing which model answered. */
export function RouteGauge({ tier, compact = false }: { tier: Tier; compact?: boolean }) {
  return (
    <div className="inline-flex items-center gap-1" role="img" aria-label={`Answered by ${MODELS[tier].label}`}>
      {([0, 1, 2] as Tier[]).map((t) => (
        <span
          key={t}
          className={[
            "rounded-full border font-medium leading-none",
            compact ? "px-2 py-1 text-[11px]" : "px-2.5 py-1.5 text-xs",
            t === tier ? STYLES[t].on : "border-rule text-muted/70 bg-transparent",
          ].join(" ")}
        >
          {MODELS[t].label.replace(" 5.5", "")}
        </span>
      ))}
    </div>
  );
}

export function tierTextClass(tier: Tier) {
  return STYLES[tier].text;
}
