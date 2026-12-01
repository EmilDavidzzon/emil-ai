import { getViewer } from "@/lib/access";
import { pct } from "@/lib/format";
import { SiteHeader } from "@/app/components/SiteHeader";
import summary from "@/eval/results/summary.json";
import weights from "@/lib/router/weights.json";
import { FrontierChart, type Strategy } from "./FrontierChart";

export const dynamic = "force-dynamic";

interface Summary {
  status: string;
  generated_at: string | null;
  n_prompts: number;
  judge_model: string | null;
  quality_definition: string;
  strategies: Strategy[];
  headline: { name: string; cost_saved: number; quality: number; quality_ci: [number, number] } | null;
  criteria?: Record<string, { quality_definition: string; strategies: Strategy[] }>;
}

export default async function ResultsPage() {
  const viewer = await getViewer().catch(() => null);
  const s = summary as unknown as Summary;
  const done = s.status === "done" && s.strategies.length > 0;
  const strict = s.criteria?.strict;

  return (
    <>
      <SiteHeader viewer={viewer} />
      <main className="mx-auto max-w-5xl px-5 pb-24 pt-14">
        <h1 className="max-w-3xl text-4xl font-semibold leading-tight tracking-tight">Does routing actually work?</h1>
        <p className="mt-4 max-w-2xl text-lg leading-relaxed text-muted">
          Cheaper is easy. The real question is how much quality you give up. Every prompt in the test set was
          answered by all three models, and a judge compared each cheaper answer with Opus&apos;s without knowing
          which was which.
        </p>

        {done && s.headline ? (
          <>
            <div className="mt-10 grid gap-6 sm:grid-cols-3">
              <Figure value={pct(s.headline.cost_saved)} label={`lower cost than always using Opus (${s.headline.name})`} />
              <Figure
                value={pct(s.headline.quality)}
                label={`of answers judged as good as Opus (95% CI ${pct(s.headline.quality_ci[0])} to ${pct(s.headline.quality_ci[1])})`}
              />
              <Figure value={String(s.n_prompts)} label={`test prompts, judged by ${s.judge_model}`} />
            </div>
            <section className="mt-12 rounded-2xl border border-rule bg-surface p-5 sm:p-6">
              <FrontierChart strategies={s.strategies} />
            </section>
            <section className="mt-8">
              <StrategyTable strategies={s.strategies} />
            </section>
            {strict && strict.strategies.length > 0 && (
              <section className="mt-16">
                <h2 className="text-xl font-semibold tracking-tight">How much the definition of good enough matters</h2>
                <p className="mt-3 max-w-2xl leading-relaxed text-muted">
                  The table above counts a cheaper answer as good enough unless it is materially worse than Opus&apos;s:
                  wrong where Opus is right, or missing something the user needs. Differences in style, length or
                  formatting count as a tie. Below, the same answers are judged strictly: the judge picks a winner on
                  any difference.
                </p>
                <div className="mt-5">
                  <StrategyTable strategies={strict.strategies} />
                </div>
              </section>
            )}
          </>
        ) : (
          <div className="mt-10 max-w-2xl rounded-2xl border border-dashed border-rule p-6 leading-relaxed text-muted">
            The offline evaluation hasn&apos;t been run yet. When it has, this page shows each strategy&apos;s cost and
            quality with confidence intervals. The router is currently running on{" "}
            {weights.trained ? "trained weights" : "hand-set prior weights"}.
          </div>
        )}

        <section className="mt-16 max-w-2xl">
          <h2 className="text-xl font-semibold tracking-tight">How it&apos;s measured</h2>
          <ul className="mt-3 space-y-3 leading-relaxed text-muted">
            <li>Each test prompt is answered by Haiku, Sonnet and Opus.</li>
            <li>
              Opus judges each cheaper answer against its own in both orders, to cancel position bias. A random sample
              is also labelled by hand to check how often the judge agrees with a person.
            </li>
            <li>A prompt&apos;s label is the cheapest model whose answer tied or beat Opus.</li>
            <li>
              The router is scored on held-out folds only, so the numbers above are never measured on prompts it was
              trained on.
            </li>
          </ul>
        </section>
      </main>
    </>
  );
}

function StrategyTable({ strategies }: { strategies: Strategy[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="num w-full min-w-[560px] text-left text-sm">
        <thead className="text-muted">
          <tr className="border-b border-rule">
            <th className="py-2 pr-4 font-medium">Strategy</th>
            <th className="py-2 pr-4 font-medium">Cost vs Opus</th>
            <th className="py-2 pr-4 font-medium">As good as Opus</th>
            <th className="py-2 font-medium">Model mix (Haiku / Sonnet / Opus)</th>
          </tr>
        </thead>
        <tbody>
          {strategies.map((st) => (
            <tr key={st.key} className="border-b border-rule">
              <td className="py-2 pr-4">{st.name}</td>
              <td className="py-2 pr-4">{pct(st.cost_rel)}</td>
              <td className="py-2 pr-4">
                {pct(st.quality)}
                {st.quality_ci && (
                  <span className="text-muted">
                    {" "}
                    ({pct(st.quality_ci[0])} to {pct(st.quality_ci[1])})
                  </span>
                )}
              </td>
              <td className="py-2">
                {st.mix ? [0, 1, 2].map((t) => pct(st.mix?.[String(t)] ?? 0)).join(" / ") : ""}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Figure({ value, label }: { value: string; label: string }) {
  return (
    <div className="border-t-2 border-ink pt-3">
      <p className="num text-4xl font-semibold tracking-tight">{value}</p>
      <p className="mt-1 text-sm leading-snug text-muted">{label}</p>
    </div>
  );
}
