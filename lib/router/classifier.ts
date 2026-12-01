import type { Tier } from "@/lib/models";
import { FEATURE_NAMES, featureVector, type Features } from "./features";
import defaultWeights from "./weights.json";

export interface Head {
  bias: number;
  weights: number[];
}

export interface RouterWeights {
  version: string;
  trained: boolean;
  features: string[];
  mean: number[];
  std: number[];
  up: Head; // P(Haiku is not good enough)
  opus: Head; // P(only Opus is good enough)
  thresholds: { up: number; opus: number };
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

// [above usual, below usual] wording for each feature, used in explanations.
const PHRASES: Record<(typeof FEATURE_NAMES)[number], [string, string]> = {
  log_chars: ["long prompt", "short prompt"],
  log_lines: ["many lines", "few lines"],
  has_code: ["involves code", "no code"],
  code_ratio: ["mostly code", "little code"],
  has_math: ["involves math", "no math"],
  n_questions: ["several questions", "few questions"],
  reasoning_kw: ["asks for reasoning", "no reasoning cues"],
  simple_kw: ["simple-task wording", "no simple-task wording"],
  creative_kw: ["creative writing", "not creative writing"],
  constraints: ["many requirements", "few requirements"],
  log_history_turns: ["long conversation", "new conversation"],
  log_history_chars: ["lots of context", "little context"],
};

export interface ClassifierResult {
  tier: Tier;
  reason: string;
  pUp: number;
  pOpus: number;
}

// Two logistic regressions on standardized features (a simple ordinal model):
//   Opus   if P(needs Opus)          >= t_opus
//   Sonnet if P(needs more than Haiku) >= t_up
//   Haiku  otherwise
export function routeByClassifier(f: Features, w: RouterWeights = defaultWeights as RouterWeights): ClassifierResult {
  if (w.features.join() !== FEATURE_NAMES.join()) {
    throw new Error("weights.json feature order doesn't match FEATURE_NAMES; retrain the router");
  }
  const x = featureVector(f).map((v, i) => (v - w.mean[i]) / (w.std[i] || 1));
  const logit = (h: Head) => h.bias + h.weights.reduce((s, wi, i) => s + wi * x[i], 0);
  const pUp = sigmoid(logit(w.up));
  const pOpus = sigmoid(logit(w.opus));

  const tier: Tier = pOpus >= w.thresholds.opus ? 2 : pUp >= w.thresholds.up ? 1 : 0;

  // Explain the decision with the two features that pushed hardest toward it,
  // phrased by whether the feature is above or below its usual level.
  const head = tier === 2 ? w.opus : w.up;
  // For a step up, name what is present ("involves math") before what is absent.
  const ranked = x
    .map((xi, i) => ({ i, xi, c: head.weights[i] * xi }))
    .sort((a, b) => (tier === 0 ? a.c - b.c : b.c - a.c));
  const preferred = tier === 0 ? ranked : [...ranked.filter((d) => d.xi > 0 && d.c > 0), ...ranked];
  const drivers = [...new Set(preferred.slice(0, 4).map(({ i, xi }) => PHRASES[FEATURE_NAMES[i]][xi >= 0 ? 0 : 1]))].slice(0, 2);

  const pctText = (v: number) => `${Math.round(v * 100)}%`;
  const lead =
    tier === 2
      ? `${pctText(pOpus)} chance only Opus will do`
      : tier === 1
        ? `${pctText(pUp)} chance Haiku falls short`
        : `${pctText(1 - pUp)} chance Haiku is enough`;
  return {
    tier,
    pUp,
    pOpus,
    reason: `${lead}: ${drivers.join(", ")}`,
  };
}
