import type Anthropic from "@anthropic-ai/sdk";
import { MODELS, costUsd, type Tier } from "@/lib/models";

const ROUTER_SYSTEM = `You are a router. Pick the cheapest Claude model that will answer the user's message as well as the strongest model would.
- haiku: simple questions, lookups, rewriting, translation, short summaries, casual chat, easy code snippets.
- sonnet: real analysis, most coding and debugging, multi-part questions, careful writing, moderate math.
- opus: hard multi-step reasoning, proofs, system design, large or subtle code, problems where a wrong answer is costly.
Judge the message, not its politeness or length alone. Answer with JSON only.`;

const SCHEMA = {
  type: "object",
  properties: {
    tier: { type: "string", enum: ["haiku", "sonnet", "opus"] },
    reason: { type: "string", description: "At most 12 words." },
  },
  required: ["tier", "reason"],
  additionalProperties: false,
} as const;

const TIER_OF: Record<string, Tier> = { haiku: 0, sonnet: 1, opus: 2 };

// LLM-as-router baseline: Haiku reads the message and picks a tier.
// Costs a little per message, which is counted against its savings.
export async function routeByLLM(client: Anthropic, prompt: string) {
  const msg = await client.messages.create({
    model: MODELS[0].id,
    max_tokens: 100,
    system: ROUTER_SYSTEM,
    messages: [{ role: "user", content: `<message>\n${prompt.slice(0, 8000)}\n</message>` }],
    output_config: { format: { type: "json_schema", schema: SCHEMA } },
  });
  const text = msg.content.map((b) => (b.type === "text" ? b.text : "")).join("");
  let tier: Tier = 1;
  let reason = "router output unreadable, defaulted to Sonnet";
  try {
    const parsed = JSON.parse(text) as { tier: string; reason: string };
    if (parsed.tier in TIER_OF) {
      tier = TIER_OF[parsed.tier];
      reason = `LLM router: ${parsed.reason}`;
    }
  } catch {
    /* keep defaults */
  }
  return { tier, reason, costUsd: costUsd(0, msg.usage) };
}
