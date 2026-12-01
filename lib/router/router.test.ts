import { test } from "node:test";
import assert from "node:assert/strict";
import { extractFeatures } from "./features";
import { routeByRules } from "./rules";
import { routeByClassifier, type RouterWeights } from "./classifier";
// A frozen copy of the hand-set weights, so retraining weights.json can't break these tests.
import priorWeights from "./prior-weights.json";
import { chooseWithCache, route } from "./index";
import { costUsd } from "../models";

const PRIOR = priorWeights as RouterWeights;

test("simple prompts go to Haiku under both routers", () => {
  for (const p of ["What's the capital of Australia?", "Translate 'good morning' into Italian", "hi!"]) {
    const f = extractFeatures(p);
    assert.equal(routeByRules(f).tier, 0, `rules: ${p}`);
    assert.equal(routeByClassifier(f, PRIOR).tier, 0, `classifier: ${p}`);
  }
});

test("proofs and design-heavy code go to Opus under the rules router", () => {
  const proof = "Prove that $\\sum_{k=1}^n k = n(n+1)/2$ by induction and derive the closed form for the sum of squares.";
  assert.equal(routeByRules(extractFeatures(proof)).tier, 2);

  const code =
    "Debug this and then refactor it. Explain why the race condition happens and compare two designs.\n```ts\nconst x = await a();\nlet y = b(x);\nreturn y;\n```";
  assert.equal(routeByRules(extractFeatures(code)).tier, 2);
});

test("ordinary code goes to Sonnet under the rules router", () => {
  const f = extractFeatures("Write a Python function that reverses a linked list.\n```python\nclass Node:\n    pass\n```");
  assert.equal(routeByRules(f).tier, 1);
});

test("Swedish keywords are detected", () => {
  assert.equal(extractFeatures("Översätt detta till engelska").simple_kw, 1);
  assert.equal(extractFeatures("Kan du förklara varför det blir så?").reasoning_kw, 1);
});

test("cache-aware switching: always upgrade, drop to Haiku even from a warm Opus cache", () => {
  assert.equal(chooseWithCache(0, 2, 5000, 100, 500, true).tier, 2);
  assert.equal(chooseWithCache(2, 0, 50_000, 100, 400, true).tier, 0);
});

test("cache-aware switching: stay on warm Opus instead of Sonnet for a long chat with a short reply", () => {
  // 80k cached tokens at Opus cache-read ($0.20/M) beats re-sending them to Sonnet at $2.50/M.
  assert.equal(chooseWithCache(2, 1, 80_000, 100, 300, true).tier, 2);
  // With a cold cache there is nothing to protect, so take the cheaper model.
  assert.equal(chooseWithCache(2, 1, 80_000, 100, 300, false).tier, 1);
});

test("manual override wins", async () => {
  const r = await route({ prompt: "hi", history: [], mode: "rules", override: 2 });
  assert.equal(r.tier, 2);
  assert.equal(r.mode, "manual");
});

test("cost: Haiku long-context rate kicks in above 100k prompt tokens", () => {
  const short = costUsd(0, { input_tokens: 100_000, output_tokens: 0 });
  const long = costUsd(0, { input_tokens: 100_001, output_tokens: 0 });
  assert.ok(Math.abs(short - 0.01) < 1e-9);
  assert.ok(long > 0.05 - 1e-6);
  assert.ok(Math.abs(costUsd(2, { input_tokens: 1_000_000, output_tokens: 1_000_000 }) - 24) < 1e-9);
});
