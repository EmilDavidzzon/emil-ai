// Model tiers and API list prices (USD per million tokens), loaded from
// lib/pricing.json. Re-check prices before publishing numbers:
// https://platform.claude.com/docs/en/about-claude/pricing
import pricing from "./pricing.json";

export type Tier = 0 | 1 | 2;

export interface Rates {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number; // 5-minute cache write
}

export interface ModelSpec {
  tier: Tier;
  id: string;
  label: string;
  maxTokens: number;
  rates: Rates;
  // Haiku 5.5 has a second, pricier rate above a prompt-length threshold.
  longContext?: { thresholdTokens: number; rates: Rates };
}

interface PricingTier {
  tier: number;
  id: string;
  label: string;
  max_tokens: number;
  rates: { input: number; output: number; cache_read: number; cache_write: number };
  long_context?: { threshold_tokens: number; rates: PricingTier["rates"] };
}

const toRates = (r: PricingTier["rates"]): Rates => ({
  input: r.input,
  output: r.output,
  cacheRead: r.cache_read,
  cacheWrite: r.cache_write,
});

// Built from lib/pricing.json, which the Python eval reads too.
export const MODELS = Object.fromEntries(
  (pricing.tiers as PricingTier[]).map((t) => [
    t.tier,
    {
      tier: t.tier as Tier,
      id: t.id,
      label: t.label,
      maxTokens: t.max_tokens,
      rates: toRates(t.rates),
      longContext: t.long_context
        ? { thresholdTokens: t.long_context.threshold_tokens, rates: toRates(t.long_context.rates) }
        : undefined,
    } satisfies ModelSpec,
  ]),
) as Record<Tier, ModelSpec>;

export const BASELINE_TIER = pricing.baseline_tier as Tier; // "always Opus" is what savings are measured against

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cache_read_input_tokens?: number | null;
  cache_creation_input_tokens?: number | null;
}

export function ratesFor(tier: Tier, promptTokens: number): Rates {
  const spec = MODELS[tier];
  if (spec.longContext && promptTokens > spec.longContext.thresholdTokens) {
    return spec.longContext.rates;
  }
  return spec.rates;
}

export function costUsd(tier: Tier, usage: Usage): number {
  const cacheRead = usage.cache_read_input_tokens ?? 0;
  const cacheWrite = usage.cache_creation_input_tokens ?? 0;
  const promptTokens = usage.input_tokens + cacheRead + cacheWrite;
  const r = ratesFor(tier, promptTokens);
  return (
    (usage.input_tokens * r.input +
      usage.output_tokens * r.output +
      cacheRead * r.cacheRead +
      cacheWrite * r.cacheWrite) /
    1_000_000
  );
}

export function tierFromId(id: string): Tier | undefined {
  const hit = Object.values(MODELS).find((m) => m.id === id);
  return hit?.tier;
}

export function clampTier(n: number): Tier {
  return Math.max(0, Math.min(2, Math.round(n))) as Tier;
}
