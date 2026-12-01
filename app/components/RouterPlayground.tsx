"use client";

import { useMemo, useState } from "react";
import { MODELS, costUsd, type Tier } from "@/lib/models";
import { extractFeatures, estimateTokens } from "@/lib/router/features";
import { routeByClassifier } from "@/lib/router/classifier";
import { routeByRules } from "@/lib/router/rules";
import { expectedOutputTokens } from "@/lib/router";
import { usd } from "@/lib/format";
import { RouteGauge, tierTextClass } from "./RouteGauge";

const EXAMPLES = [
  "What's the capital of Australia?",
  "Rewrite this to sound friendlier: we need the report by Friday.",
  "Write a SQL query that finds customers whose spend dropped more than 30% quarter over quarter.",
  "Prove that the OLS estimator is unbiased under the Gauss-Markov assumptions, and explain which assumption fails with omitted variable bias.",
];

// Runs the real router in the browser. No model is called, so it costs nothing
// and works for visitors who don't have access.
export function RouterPlayground({ mode }: { mode: "rules" | "classifier" | "llm" }) {
  const [text, setText] = useState(EXAMPLES[3]);

  const result = useMemo(() => {
    const prompt = text.trim();
    if (!prompt) return null;
    const f = extractFeatures(prompt);
    const rules = routeByRules(f);
    const clf = routeByClassifier(f);
    const main = mode === "rules" ? rules : clf;
    const other = mode === "rules" ? { name: "classifier", ...clf } : { name: "rules", ...rules };
    const usage = { input_tokens: estimateTokens(prompt) + 40, output_tokens: expectedOutputTokens(f) };
    return {
      tier: main.tier as Tier,
      reason: main.reason,
      other,
      cost: costUsd(main.tier, usage),
      opusCost: costUsd(2, usage),
    };
  }, [text, mode]);

  return (
    <div className="rounded-2xl border border-rule bg-surface p-5 sm:p-6">
      <label htmlFor="playground" className="text-sm font-medium">
        Type a message and watch where it would go
      </label>
      <textarea
        id="playground"
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={3}
        className="mt-2 w-full resize-y rounded-xl border border-rule bg-paper/60 p-3 text-[15px] leading-relaxed focus:border-ink focus:outline-none"
      />
      <div className="mt-2 flex flex-wrap gap-2">
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            type="button"
            onClick={() => setText(ex)}
            className="max-w-[18rem] truncate rounded-full border border-rule px-3 py-1 text-xs text-muted hover:border-ink hover:text-ink"
          >
            {ex}
          </button>
        ))}
      </div>

      {result && (
        <div className="mt-5 grid gap-4 border-t border-rule pt-5 sm:grid-cols-[auto_1fr] sm:items-start sm:gap-6">
          <RouteGauge tier={result.tier} />
          <div className="text-sm leading-relaxed">
            <p>
              <span className={`font-semibold ${tierTextClass(result.tier)}`}>{MODELS[result.tier].label}</span>
              <span className="text-muted">, {result.reason}.</span>
            </p>
            <p className="num mt-1 text-muted">
              A typical reply would cost about {usd(result.cost)}, against {usd(result.opusCost)} on Opus.
            </p>
            <p className="mt-1 text-muted">
              The {result.other.name} router would pick {MODELS[result.other.tier as Tier].label}.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
