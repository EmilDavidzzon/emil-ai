import type Anthropic from "@anthropic-ai/sdk";
import { MODELS, type Tier } from "@/lib/models";
import { extractFeatures, estimateTokens, type Features, type HistoryMessage } from "./features";
import { routeByRules } from "./rules";
import { routeByClassifier } from "./classifier";
import { routeByLLM } from "./llm";

export type RouterMode = "rules" | "classifier" | "llm";

export interface ConversationState {
  tier?: Tier; // model the conversation is currently on
  lastTurnAt?: number; // epoch ms of the previous reply, to know if the cache is still warm
}

export interface RouteInput {
  prompt: string;
  history: HistoryMessage[];
  mode: RouterMode;
  conversation?: ConversationState;
  override?: Tier; // user picked a model by hand
  now?: number;
}

export interface RouteResult {
  tier: Tier; // model actually used
  decidedTier: Tier; // what the router wanted for this message alone
  reason: string;
  mode: RouterMode | "manual";
  features: Features;
  score: Record<string, number> | null;
  routerCostUsd: number;
}

const CACHE_TTL_MS = 5 * 60 * 1000;

export function expectedOutputTokens(f: Features): number {
  return 350 + (f.has_code ? 600 : 0) + (f.reasoning_kw > 0 ? 300 : 0) + (f.has_math ? 300 : 0);
}

/**
 * Prompt caching is per model. Staying on the current model lets us read the
 * conversation history from cache; switching means paying full price for the
 * history on the new model. Compare the two expected costs for this turn.
 *
 * The non-obvious result: dropping from Opus or Sonnet to Haiku is almost always
 * cheaper even with a cold cache, because Haiku 5.5's uncached input is cheaper
 * than Opus's cached input. Dropping from Opus to Sonnet often is NOT cheaper on
 * a long conversation with a short expected reply.
 */
export function turnCost(
  tier: Tier,
  historyTokens: number,
  newTokens: number,
  outTokens: number,
  historyCached: boolean,
): number {
  const r = MODELS[tier].rates;
  const history = historyCached ? historyTokens * r.cacheRead : historyTokens * r.cacheWrite;
  return (history + newTokens * r.cacheWrite + outTokens * r.output) / 1_000_000;
}

export function chooseWithCache(
  current: Tier | undefined,
  target: Tier,
  historyTokens: number,
  newTokens: number,
  outTokens: number,
  cacheWarm: boolean,
): { tier: Tier; note: string | null } {
  if (current === undefined || current === target) return { tier: target, note: null };
  if (target > current) return { tier: target, note: `upgraded from ${MODELS[current].label}` };

  const stay = turnCost(current, historyTokens, newTokens, outTokens, cacheWarm);
  const move = turnCost(target, historyTokens, newTokens, outTokens, false);
  if (move < stay) return { tier: target, note: `switched down from ${MODELS[current].label}, cheaper even without cache` };
  return {
    tier: current,
    note: `stayed on ${MODELS[current].label}: its cached history makes it cheaper than switching to ${MODELS[target].label}`,
  };
}

export async function route(input: RouteInput, client?: Anthropic): Promise<RouteResult> {
  const features = extractFeatures(input.prompt, input.history);

  if (input.override !== undefined) {
    return {
      tier: input.override,
      decidedTier: input.override,
      reason: "picked manually",
      mode: "manual",
      features,
      score: null,
      routerCostUsd: 0,
    };
  }

  let decided: Tier;
  let reason: string;
  let score: Record<string, number> | null = null;
  let routerCostUsd = 0;

  if (input.mode === "rules") {
    ({ tier: decided, reason } = routeByRules(features));
  } else if (input.mode === "llm") {
    if (!client) throw new Error("LLM router needs an Anthropic client");
    const r = await routeByLLM(client, input.prompt);
    decided = r.tier;
    reason = r.reason;
    routerCostUsd = r.costUsd;
  } else {
    const r = routeByClassifier(features);
    decided = r.tier;
    reason = r.reason;
    score = { p_up: r.pUp, p_opus: r.pOpus };
  }

  const now = input.now ?? Date.now();
  const conv = input.conversation ?? {};
  const cacheWarm = conv.lastTurnAt !== undefined && now - conv.lastTurnAt < CACHE_TTL_MS;
  const historyTokens = input.history.reduce((n, m) => n + estimateTokens(m.content), 0);
  const { tier, note } = chooseWithCache(
    conv.tier,
    decided,
    historyTokens,
    estimateTokens(input.prompt),
    expectedOutputTokens(features),
    cacheWarm,
  );

  return {
    tier,
    decidedTier: decided,
    reason: note ? `${reason}; ${note}` : reason,
    mode: input.mode,
    features,
    score,
    routerCostUsd,
  };
}
