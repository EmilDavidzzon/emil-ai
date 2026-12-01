// Usage: npm run features -- eval/data/prompts.jsonl > eval/data/features.jsonl
// Computes router features (and the rules router's decision) with the exact code
// the app runs, so the Python training never re-implements them.
import { readFileSync } from "node:fs";
import { FEATURE_NAMES, extractFeatures, featureVector } from "../lib/router/features";
import { routeByRules } from "../lib/router/rules";
import { routeByClassifier } from "../lib/router/classifier";

const file = process.argv[2];
if (!file) {
  console.error("Usage: npm run features -- <prompts.jsonl>");
  process.exit(1);
}

const lines = readFileSync(file, "utf8").split("\n").filter((l) => l.trim());
for (const line of lines) {
  const row = JSON.parse(line) as { id: string; prompt: string };
  const f = extractFeatures(row.prompt);
  process.stdout.write(
    JSON.stringify({
      id: row.id,
      feature_names: FEATURE_NAMES,
      vector: featureVector(f),
      rules_tier: routeByRules(f).tier,
      current_classifier_tier: routeByClassifier(f).tier,
    }) + "\n",
  );
}
