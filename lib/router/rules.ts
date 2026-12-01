import type { Tier } from "@/lib/models";
import type { Features } from "./features";

export interface Decision {
  tier: Tier;
  reason: string;
}

// Hand-written baseline. Transparent, free to run, and the thing the trained
// classifier has to beat in the eval.
export function routeByRules(f: Features): Decision {
  const chars = Math.expm1(f.log_chars);

  if (f.has_math && f.reasoning_kw >= 1) return { tier: 2, reason: "math that needs a derivation or proof" };
  if (f.has_code && (f.reasoning_kw >= 2 || chars > 6000))
    return { tier: 2, reason: "large or design-heavy coding task" };
  if (f.reasoning_kw >= 3 && f.constraints >= 3)
    return { tier: 2, reason: "multi-step reasoning with many constraints" };

  if (f.has_code || f.has_math) return { tier: 1, reason: "code or math" };
  if (f.reasoning_kw >= 1) return { tier: 1, reason: "asks for analysis or reasoning" };
  if (chars > 2500) return { tier: 1, reason: "long prompt" };
  if (f.constraints >= 4) return { tier: 1, reason: "many explicit requirements" };

  if (f.simple_kw >= 1) return { tier: 0, reason: "simple transformation or lookup" };
  if (chars < 300) return { tier: 0, reason: "short, simple question" };
  return { tier: 0, reason: "no signs of a hard task" };
}
