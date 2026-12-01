"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { MODELS, type Tier } from "@/lib/models";
import { usd } from "@/lib/format";
import { RouteGauge, tierTextClass } from "./RouteGauge";

interface Meta {
  tier: Tier;
  decidedTier: Tier;
  label: string;
  reason: string;
  mode: string;
}
interface Done {
  costUsd: number;
  baselineCostUsd: number;
  usage: { input: number; output: number; cacheRead: number; cacheWrite: number };
  stopReason: string | null;
}
interface UIMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  meta?: Meta;
  done?: Done;
}

type Choice = "auto" | Tier;
const CHOICES: { value: Choice; label: string }[] = [
  { value: "auto", label: "Auto" },
  { value: 0, label: "Haiku" },
  { value: 1, label: "Sonnet" },
  { value: 2, label: "Opus" },
];

const uid = () => crypto.randomUUID();

export function Chat({ email }: { email: string }) {
  const [conversationId, setConversationId] = useState(uid);
  const [messages, setMessages] = useState<UIMessage[]>([]);
  const [input, setInput] = useState("");
  const [choice, setChoice] = useState<Choice>("auto");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [convTier, setConvTier] = useState<Tier | undefined>();
  const [lastTurnAt, setLastTurnAt] = useState<number | undefined>();
  const [totals, setTotals] = useState({ spent: 0, baseline: 0 });
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  function newChat() {
    setConversationId(uid());
    setMessages([]);
    setConvTier(undefined);
    setLastTurnAt(undefined);
    setError(null);
    inputRef.current?.focus();
  }

  async function stream(
    history: UIMessage[],
    assistantId: string,
    extra: { override?: Tier | null; retryFromTier?: Tier | null },
  ): Promise<boolean> {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        conversationId,
        messages: history.map(({ role, content }) => ({ role, content })),
        conversation: { tier: convTier, lastTurnAt },
        ...extra,
      }),
    });
    if (!res.ok || !res.body) {
      const body = await res.json().catch(() => ({ error: `Request failed (${res.status})` }));
      setError(body.error ?? `Request failed (${res.status})`);
      return false;
    }

    const patch = (fn: (m: UIMessage) => UIMessage) =>
      setMessages((ms) => ms.map((m) => (m.id === assistantId ? fn(m) : m)));

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let ok = true;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.type === "meta") {
          patch((m) => ({ ...m, meta: ev }));
          setConvTier(ev.tier);
        } else if (ev.type === "delta") {
          patch((m) => ({ ...m, content: m.content + ev.text }));
        } else if (ev.type === "done") {
          patch((m) => ({ ...m, done: ev }));
          setTotals((t) => ({ spent: t.spent + ev.costUsd, baseline: t.baseline + ev.baselineCostUsd }));
          setLastTurnAt(Date.now());
        } else if (ev.type === "error") {
          setError(ev.message);
          ok = false;
        }
      }
    }
    return ok;
  }

  async function send() {
    const text = input.trim();
    if (!text || busy) return;
    setError(null);
    setBusy(true);
    const user: UIMessage = { id: uid(), role: "user", content: text };
    const assistant: UIMessage = { id: uid(), role: "assistant", content: "" };
    const history = [...messages, user];
    setMessages([...history, assistant]);
    setInput("");

    const ok = await stream(history, assistant.id, { override: choice === "auto" ? null : choice }).catch((e) => {
      setError(e instanceof Error ? e.message : "Network error");
      return false;
    });
    if (!ok) {
      // Roll back so the conversation stays a clean user/assistant alternation.
      setMessages(messages);
      setInput(text);
    }
    setBusy(false);
  }

  async function retryStronger(index: number) {
    const target = messages[index];
    if (busy || !target.done || !target.meta) return;
    setError(null);
    setBusy(true);
    const history = messages.slice(0, index);
    const replacement: UIMessage = { id: uid(), role: "assistant", content: "" };
    setMessages([...history, replacement]);
    const ok = await stream(history, replacement.id, { retryFromTier: target.meta.tier }).catch(() => false);
    if (!ok) setMessages(messages);
    setBusy(false);
  }

  const saved = Math.max(0, totals.baseline - totals.spent);
  const spentShare = totals.baseline > 0 ? Math.min(1, totals.spent / totals.baseline) : 0;
  const lastAssistant = messages.map((m) => m.role).lastIndexOf("assistant");

  return (
    <div className="mx-auto flex min-h-[calc(100dvh-65px)] max-w-3xl flex-col px-5">
      {/* Session ledger: what this chat cost against sending everything to Opus. */}
      <div className="sticky top-0 z-10 -mx-5 border-b border-rule bg-paper/95 px-5 py-3 backdrop-blur">
        <div className="flex items-baseline justify-between gap-4 text-sm">
          <p className="num">
            <span className="font-semibold">{usd(totals.spent)}</span>
            <span className="text-muted"> spent this chat, </span>
            <span className="font-semibold text-haiku">{usd(saved)}</span>
            <span className="text-muted"> saved against Opus</span>
          </p>
          <button onClick={newChat} className="shrink-0 text-muted hover:text-ink" type="button">
            New chat
          </button>
        </div>
        <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-haiku-soft" aria-hidden>
          <div
            className="h-full rounded-full bg-ink transition-[width] duration-500"
            style={{ width: totals.baseline ? `${Math.max(1.5, spentShare * 100)}%` : "0%" }}
          />
        </div>
      </div>

      <div className="flex-1 py-8">
        {messages.length === 0 && (
          <div className="max-w-xl pt-10 text-muted">
            <h1 className="text-2xl font-semibold tracking-tight text-ink">Ask anything.</h1>
            <p className="mt-3 leading-relaxed">
              Each message goes to the cheapest model that should handle it. Under every answer you&apos;ll see which
              model replied, why, and what it cost. If an answer falls short, send it to a stronger model.
            </p>
            <p className="mt-3 text-sm">Signed in as {email}. Conversations aren&apos;t stored anywhere.</p>
          </div>
        )}

        <ol className="space-y-8">
          {messages.map((m, i) => (
            <li key={m.id}>
              {m.role === "user" ? (
                <div className="ml-auto w-fit max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-ink px-4 py-3 text-[15px] leading-relaxed text-paper">
                  {m.content}
                </div>
              ) : (
                <article>
                  {m.meta && (
                    <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-2">
                      <RouteGauge tier={m.meta.tier} compact />
                      <p className="text-sm text-muted">
                        <span className={`font-medium ${tierTextClass(m.meta.tier)}`}>{m.meta.label}</span>, {m.meta.reason}
                      </p>
                    </div>
                  )}
                  {m.content ? (
                    <div className="answer">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                    </div>
                  ) : (
                    <p className="animate-pulse text-sm text-muted">{m.meta ? "Writing…" : "Choosing a model…"}</p>
                  )}
                  {m.done && (
                    <div className="num mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-muted">
                      <span>
                        {usd(m.done.costUsd)} here, {usd(m.done.baselineCostUsd)} on Opus
                      </span>
                      <span>
                        {m.done.usage.input + m.done.usage.cacheRead + m.done.usage.cacheWrite} in
                        {m.done.usage.cacheRead > 0 && ` (${m.done.usage.cacheRead} from cache)`}, {m.done.usage.output} out
                      </span>
                      {m.done.stopReason === "max_tokens" && <span className="text-danger">cut off at length limit</span>}
                      <span className="ml-auto flex items-center gap-1">
                        {i === lastAssistant && m.meta && m.meta.tier < 2 && (
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => retryStronger(i)}
                            className="rounded-full border border-rule px-2.5 py-1 text-ink hover:border-ink disabled:opacity-50"
                          >
                            Ask {MODELS[(m.meta.tier + 1) as Tier].label.replace(" 5.5", "")} instead
                          </button>
                        )}
                      </span>
                    </div>
                  )}
                </article>
              )}
            </li>
          ))}
        </ol>
        <div ref={bottomRef} />
      </div>

      <div className="sticky bottom-0 -mx-5 border-t border-rule bg-paper px-5 pb-5 pt-3">
        {error && (
          <p role="alert" className="mb-2 text-sm text-danger">
            {error}
          </p>
        )}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            send();
          }}
          className="rounded-2xl border border-rule bg-surface p-2 focus-within:border-ink"
        >
          <label htmlFor="message" className="sr-only">
            Message
          </label>
          <textarea
            id="message"
            ref={inputRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                send();
              }
            }}
            rows={Math.min(8, Math.max(2, input.split("\n").length))}
            placeholder="Message Emil.ai"
            className="w-full resize-none bg-transparent px-2 py-1.5 text-[15px] leading-relaxed focus:outline-none"
          />
          <div className="flex items-center justify-between gap-3 px-1">
            <div role="radiogroup" aria-label="Model" className="flex gap-1 text-xs">
              {CHOICES.map((c) => (
                <button
                  key={c.label}
                  type="button"
                  role="radio"
                  aria-checked={choice === c.value}
                  onClick={() => setChoice(c.value)}
                  className={`rounded-full px-2.5 py-1 ${
                    choice === c.value ? "bg-ink text-paper" : "text-muted hover:text-ink"
                  }`}
                >
                  {c.label}
                </button>
              ))}
            </div>
            <button
              type="submit"
              disabled={busy || !input.trim()}
              className="rounded-full bg-ink px-4 py-1.5 text-sm font-medium text-paper disabled:opacity-40"
            >
              {busy ? "Answering" : "Send"}
            </button>
          </div>
        </form>
        {convTier !== undefined && choice === "auto" && (
          <p className="mt-2 text-xs text-muted">
            This chat is on <span className={tierTextClass(convTier)}>{MODELS[convTier].label}</span>. The router
            only switches when the new model is cheaper even after losing the cached history, or when a message
            needs a stronger model.
          </p>
        )}
      </div>
    </div>
  );
}
