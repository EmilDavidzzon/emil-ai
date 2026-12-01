import type { MessageParam } from "@anthropic-ai/sdk/resources/messages";
import { anthropic } from "@/lib/anthropic";
import { getViewer, rateLimit } from "@/lib/access";
import { env } from "@/lib/env";
import { BASELINE_TIER, MODELS, clampTier, costUsd, type Tier } from "@/lib/models";
import { route, type RouteResult } from "@/lib/router";
import type { HistoryMessage } from "@/lib/router/features";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

const SYSTEM = `You are Emil.ai, a helpful assistant. Be direct and concise. Use Markdown when it helps readability.`;
const MAX_MESSAGES = 60;
const MAX_TOTAL_CHARS = 200_000;

interface ChatBody {
  conversationId: string;
  messages: HistoryMessage[];
  conversation?: { tier?: number; lastTurnAt?: number };
  override?: number | null;
  retryFromTier?: number | null; // "ask a stronger model": the tier that answered last time
}

function bad(status: number, error: string) {
  return Response.json({ error }, { status });
}

function validate(body: unknown): ChatBody | string {
  const b = body as Partial<ChatBody>;
  if (!b || typeof b.conversationId !== "string" || !/^[0-9a-f-]{36}$/i.test(b.conversationId))
    return "conversationId must be a UUID";
  if (!Array.isArray(b.messages) || b.messages.length === 0 || b.messages.length > MAX_MESSAGES)
    return `messages must have 1 to ${MAX_MESSAGES} items`;
  let chars = 0;
  for (const [i, m] of b.messages.entries()) {
    if (!m || typeof m.content !== "string" || !m.content.trim()) return "every message needs text content";
    const expected = i % 2 === 0 ? "user" : "assistant";
    if (m.role !== expected) return "messages must alternate user/assistant, starting with user";
    chars += m.content.length;
  }
  if (b.messages[b.messages.length - 1].role !== "user") return "last message must be from the user";
  if (chars > MAX_TOTAL_CHARS) return "conversation is too long; start a new one";
  return b as ChatBody;
}

export async function POST(req: Request) {
  const viewer = await getViewer();
  if (!viewer) return bad(401, "You need an invite link to chat.");

  const parsed = validate(await req.json().catch(() => null));
  if (typeof parsed === "string") return bad(400, parsed);
  const body = parsed;

  const limited = rateLimit(viewer);
  if (!limited.ok) return bad(429, `You've hit the hourly message limit. Try again in about ${limited.retryInMin} minutes.`);

  const client = anthropic();
  const history = body.messages.slice(0, -1);
  const prompt = body.messages[body.messages.length - 1].content;

  // Decide the model.
  let decision: RouteResult;
  if (body.retryFromTier !== undefined && body.retryFromTier !== null) {
    // "Ask a stronger model": one tier above whatever answered last time.
    const from = clampTier(body.retryFromTier);
    if (from >= 2) return bad(400, "That answer already came from the strongest model.");
    const tier = clampTier(from + 1);
    decision = await route({ prompt, history, mode: env.routerMode(), override: tier });
    decision = { ...decision, reason: `you asked for a stronger model than ${MODELS[from as Tier].label}` };
  } else {
    const override = body.override === null || body.override === undefined ? undefined : clampTier(body.override);
    const conv = body.conversation ?? {};
    decision = await route(
      {
        prompt,
        history,
        mode: env.routerMode(),
        override,
        conversation: {
          tier: conv.tier === undefined ? undefined : clampTier(conv.tier),
          lastTurnAt: typeof conv.lastTurnAt === "number" ? conv.lastTurnAt : undefined,
        },
      },
      client,
    );
  }

  const spec = MODELS[decision.tier];

  // Mark the newest message as a cache breakpoint: the whole conversation up to
  // here gets cached, and next turn reads it back at the cache-read rate.
  const apiMessages: MessageParam[] = body.messages.map((m, i) =>
    i === body.messages.length - 1
      ? { role: m.role, content: [{ type: "text", text: m.content, cache_control: { type: "ephemeral" } }] }
      : { role: m.role, content: m.content },
  );

  const encoder = new TextEncoder();
  const started = Date.now();

  const stream = new ReadableStream({
    async start(controller) {
      const send = (obj: unknown) => controller.enqueue(encoder.encode(JSON.stringify(obj) + "\n"));
      send({
        type: "meta",
        tier: decision.tier,
        decidedTier: decision.decidedTier,
        model: spec.id,
        label: spec.label,
        reason: decision.reason,
        mode: decision.mode,
      });

      let text = "";
      try {
        const s = client.messages.stream({
          model: spec.id,
          max_tokens: spec.maxTokens,
          system: SYSTEM,
          messages: apiMessages,
        });
        for await (const ev of s) {
          if (ev.type === "content_block_delta" && ev.delta.type === "text_delta") {
            text += ev.delta.text;
            send({ type: "delta", text: ev.delta.text });
          }
        }
        const final = await s.finalMessage();
        const usage = final.usage;
        const cost = costUsd(decision.tier, usage);
        const baseline = costUsd(BASELINE_TIER, usage);

        // One structured log line per message (visible in the host's logs). No prompt text is kept.
        console.log(
          JSON.stringify({
            event: "chat",
            user: viewer.email,
            mode: decision.mode,
            decided_tier: decision.decidedTier,
            tier: decision.tier,
            input: usage.input_tokens,
            output: usage.output_tokens,
            cache_read: usage.cache_read_input_tokens ?? 0,
            cost_usd: +(cost + decision.routerCostUsd).toFixed(6),
            baseline_usd: +baseline.toFixed(6),
            ms: Date.now() - started,
          }),
        );

        send({
          type: "done",
          usage: {
            input: usage.input_tokens,
            output: usage.output_tokens,
            cacheRead: usage.cache_read_input_tokens ?? 0,
            cacheWrite: usage.cache_creation_input_tokens ?? 0,
          },
          costUsd: cost + decision.routerCostUsd,
          baselineCostUsd: baseline,
          stopReason: final.stop_reason,
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : "Unknown error";
        console.error(JSON.stringify({ event: "chat_error", user: viewer.email, tier: decision.tier, message }));
        send({ type: "error", message: text ? `Stream interrupted: ${message}` : message });
      } finally {
        controller.close();
      }
    },
  });

  return new Response(stream, {
    headers: { "Content-Type": "application/x-ndjson; charset=utf-8", "Cache-Control": "no-store" },
  });
}
