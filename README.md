# Emil.ai: a cost-aware Claude router

A chat app that sends each message to the cheapest Claude model likely to answer it as well as the strongest one, shows the user which model answered and why, and keeps a running ledger of what that saved. An offline evaluation measures the trade-off between cost and answer quality, with confidence intervals.

Opus 5.5 costs 40 times as much as Haiku 5.5 per token. Most messages don't need Opus. The hard part is knowing which ones do without giving up quality, and proving it.

![Landing page with the live router demo](docs/landing.png)

## What's in it

- **Three routers, one interface.** A hand-written rules router, a logistic-regression classifier trained on judged data, and an LLM router (Haiku picks the model). Switch with `ROUTER_MODE`. The eval compares all three against always-Haiku, always-Sonnet, always-Opus and an oracle.
- **Cache-aware switching.** Prompt caching is per model, so moving a conversation to a different model throws away its cached history. The router compares the expected cost of staying against switching before it moves a conversation (see below).
- **Transparent answers.** Every reply shows the model, the reason it was picked, its cost and what the same tokens would have cost on Opus. If an answer falls short, one click resends it to the next model up.
- **Invite-only chat on a public site, with no database.** Anyone can open the site, try the router demo (it runs in the browser, so it costs nothing) and read the results. Chatting needs a personal invite link, which is a signed, expiring token (HMAC-SHA256) carrying the person's email. Nothing is stored server-side.
- **Spending guards.** A monthly spend limit on the Claude Console key is the hard cap. On top of that: capped `max_tokens` per model, a size limit on conversations, and a per-person hourly message limit.

## How routing works

```mermaid
flowchart LR
  U[Message] --> F[Feature extraction<br/>lib/router/features.ts]
  F --> R{Router mode}
  R -->|rules| RU[Hand-written rules]
  R -->|classifier| CL[Two logistic regressions<br/>P needs more than Haiku<br/>P needs Opus]
  R -->|llm| LL[Haiku picks a tier]
  RU & CL & LL --> D[Wanted tier]
  D --> C{Cache-aware check<br/>vs the conversation's current model}
  C --> M[Haiku / Sonnet / Opus]
  M --> S[Stream answer + log tokens, cost, features]
```

The classifier is an ordinal model built from two logistic regressions on twelve lexical features (length, code, math, reasoning cues, simple-task cues, constraints, conversation length). It routes to Opus if P(only Opus is good enough) clears one threshold, to Sonnet if P(Haiku falls short) clears another, and to Haiku otherwise. Thresholds are chosen on cross-validated predictions for a target quality level.

Features are computed by one TypeScript file. The Python training code calls `npm run features` instead of re-implementing them, so training and serving can't drift apart. Prices live in `lib/pricing.json`, which both the app and the eval read.

### Why the router doesn't just pick a model per message

Once a conversation is long, its history is most of the input. On the model it's already using, that history is read from cache at a tenth to a twentieth of the normal input price. Switching models means paying to cache it again on the new model. For a 50,000-token conversation with a short reply expected:

| Next turn | Cost |
|---|---|
| Stay on Opus (warm cache) | $0.019 |
| Switch to Sonnet | $0.129 |
| Switch to Haiku | $0.007 |

Dropping from Opus to Sonnet costs seven times more than staying. Dropping to Haiku is still cheaper, because Haiku's uncached input is cheaper than Opus's cached input. So the router always moves **up** when a message needs a stronger model, and only moves **down** when the cheaper model wins after paying for the lost cache (`chooseWithCache` in `lib/router/index.ts`, covered by unit tests).

## How quality is measured

1. `run_models.py`: every eval prompt is answered by Haiku, Sonnet and Opus (Message Batches API, half price).
2. `judge.py`: a judge model compares each cheaper answer with Opus's, blind, in both orders to cancel position bias. A cheaper answer counts as "as good as Opus" if it doesn't lose on balance. Each prompt's label is the cheapest model that was good enough. `--criterion material` (the default) only picks a winner for correctness or missing substance; `--criterion strict` picks one on any difference.
3. `agreement.py`: you hand-label a random sample and get raw agreement and Cohen's kappa against the judge.
4. `train_router.py`: picks the regularization strength by cross-validated log loss, sweeps thresholds on the held-out predictions, refits on all data, and writes `lib/router/weights.json` if the result beats always-Sonnet (or with `--force-write`).
5. `analyze.py`: cost and quality for every strategy with 95% bootstrap intervals, quality by prompt category, `results/summary.json` for the results page and `results/frontier.png` for this README.

Quality is "share of prompts where the routed answer was judged at least as good as Opus's", reported under both criteria on the same answers. Cost is the real token cost of the routed answers, including the LLM router's own calls, relative to always using Opus.

## Results

From `analyze.py` on 58 judged seed prompts (judge: Opus 5.5, blind, both orders). Intervals are 95% bootstrap intervals. "Classifier (trained)" is the router the site runs, scored on cross-validated predictions, so never on a prompt it was trained on.

### Good enough = not materially worse than Opus (headline)

A cheaper answer counts as good enough unless it's wrong where Opus is right, or misses something the user needs. Differences in style, length or formatting count as a tie.

| Strategy | Cost vs Opus | As good as Opus | 95% CI |
|---|---:|---:|---|
| Always Haiku | 2.2% | 74.1% | 62% to 84% |
| Always Sonnet | 39.5% | 93.1% | 86% to 98% |
| Always Opus | 100.0% | 100.0% |  |
| Rules | 44.2% | 87.9% | 79% to 95% |
| Classifier (trained) | 36.7% | 91.4% | 83% to 98% |
| LLM router | 48.6% | 89.7% | 81% to 97% |
| Oracle | 34.3% | 100.0% | 100% to 100% |

![Cost vs quality for each routing strategy](eval/results/frontier.png)

### Good enough = strict parity with Opus

Same answers, but the judge picks a winner on any difference.

| Strategy | Cost vs Opus | As good as Opus | 95% CI |
|---|---:|---:|---|
| Always Haiku | 2.2% | 31.0% | 19% to 43% |
| Always Sonnet | 39.5% | 62.1% | 48% to 74% |
| Always Opus | 100.0% | 100.0% |  |
| Rules | 44.2% | 46.6% | 33% to 59% |
| Classifier (trained) | 36.7% | 62.1% | 48% to 74% |
| LLM router | 48.6% | 44.8% | 33% to 57% |
| Oracle | 77.8% | 100.0% | 100% to 100% |

### Takeaways

- Haiku 5.5 alone is good enough for 74% of prompts, at 2% of Opus's cost.
- Perfect routing (the oracle) would cost 34% of always-Opus with no loss in quality. That's the ceiling a router is chasing.
- Always-Sonnet is a strong baseline: 93% at 40% of the cost. On 58 prompts the trained classifier (91% at 37%) can't be told apart from it; the gap is a single prompt.
- The hand-written rules and the LLM router both cost more than always-Sonnet and do worse.
- How you define "good enough" changes everything. Under strict parity with Opus, Haiku matches on 31% of prompts and even perfect routing saves only 22%.
- Only 3 of 58 prompts needed Opus, so the router can't yet learn when Opus is necessary. The next step is more prompts, especially hard ones.

## Setup

You need Node 20+ and a Claude Console API key. There's no database to set up.

### 1. Anthropic

1. In the [Claude Console](https://platform.claude.com), use the organization linked to your Claude Max plan so requests draw from the monthly API credits. Claim the credits under billing if you haven't.
2. Create an API key.
3. Set a monthly spend limit (for example $20). This is what actually guarantees the app can't spend more than you intend.

### 2. Run locally

```bash
cp .env.example .env.local   # add ANTHROPIC_API_KEY and ADMIN_EMAIL
npm run secret               # paste the output into INVITE_SECRET in .env.local
npm install
npm test                     # router and invite tests
npm run dev
npm run invite -- you@example.com 365   # your own link; open it to sign in
```

### 3. Deploy

Import the GitHub repo into Vercel and add the same environment variables before the first deploy. Set `NEXT_PUBLIC_SITE_URL` to the production URL (for example `https://emil-ai.vercel.app`) and redeploy after changing it, since `NEXT_PUBLIC_` values are fixed at build time. Replies stream for up to 300 seconds (`maxDuration` in `app/api/chat/route.ts`), which is the Vercel Hobby maximum.

### Inviting people

```bash
npm run invite -- recruiter@company.com      # valid 30 days
npm run invite -- recruiter@company.com 7    # valid 7 days
```

Run it locally with the same `INVITE_SECRET` and `NEXT_PUBLIC_SITE_URL` as production and send the printed link. Opening it signs that browser in. To cut someone off before their link expires, add their email to `REVOKED_EMAILS` and redeploy. To cut everyone off, change `INVITE_SECRET`.

## Running the evaluation

```bash
cd eval
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...

python run_models.py                                    # answers from all three models
python judge.py                                         # blind pairwise judging -> labels
(cd .. && npm run -s features -- eval/data/prompts.jsonl > eval/data/features.jsonl)
python route_llm.py                                     # optional LLM-router baseline
python train_router.py --target-quality 0.9             # add --force-write to always update lib/router/weights.json
python analyze.py                                       # writes results/summary.json
```

`data/prompts.jsonl` ships with 58 hand-written seed prompts across 17 categories. That's enough to test the pipeline, not to trust the thresholds. Add your own real questions to the file (one JSON object per line with `id`, `category`, `prompt`); aim for 200 or more. At batch prices the seed set should cost about $2 to run end to end, and 300 prompts somewhat under $10, which fits easily in the monthly credits. Most of that is Opus judging.

## Limitations

- **Judge bias.** An Opus judge may prefer Opus-style answers, which makes the eval conservative about cheaper models. `judge.py --judge-model` lets you rerun with a different judge, and `agreement.py` checks the judge against human labels.
- **Small data.** With under ~150 labelled prompts the thresholds are noisy. The bootstrap intervals show how much.
- **Thresholds are tuned where they're scored.** Thresholds are chosen on the same cross-validated predictions they're scored on, so the trained row is slightly optimistic.
- **Lexical features.** Twelve hand-made features are interpretable and run in the browser, but they miss meaning. Sentence embeddings would be the next step, at the cost of an embedding call per message.
- **Live savings are estimates.** The live ledger prices the same tokens at Opus rates. Opus might have written a longer or shorter reply. The offline eval measures real answers.
- **No per-person budget.** Without a database the app can't track spend per person. The hourly message limit lives in server memory, so it resets on restarts and isn't shared between server instances. The Console spend limit is the real cap.
- **Invite links can be forwarded.** Anyone holding a valid link gets in as that email until it expires or is revoked. Keep expiry short for people you don't know.
- **No usage history.** Conversations aren't stored, so there's no live savings dashboard and real prompts don't flow back into training. Each message writes one metadata line (model, tokens, cost, no prompt text) to the server logs.

## Project structure

```
app/
  page.tsx                 landing page with the router demo, or the chat when signed in
  api/chat/route.ts        invite check, rate limit, routing, streaming
  invite/route.ts          turns an invite link into a sign-in cookie
  access/                  how to get an invite
  results/                 evaluation results
lib/
  router/                  features, rules, classifier (+ weights.json), LLM router, cache-aware switching, tests
  invite.ts                signed invite tokens (+ tests)
  pricing.json, models.ts  prices and cost calculation
scripts/
  invite.ts                npm run invite -- <email> [days]
  extract-features.ts      router features for the Python eval
eval/                      the offline evaluation pipeline (Python)
```
