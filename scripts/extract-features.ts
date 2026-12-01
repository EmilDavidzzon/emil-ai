// Usage: npm run features -- eval/data/prompts.jsonl > eval/data/features.jsonl
// Computes router features (and the rules router's decision) with the exact code
// the app runs, so the Python training never re-implements them.
// classifier_version records which lib/router/weights.json produced
// current_classifier_tier, so analyze.py can refuse stale features after a retrain.
import { readFileSync } from "node:fs";
import { FEATURE_NAMES, extractFeatures, featureVector } from "../lib/router/features";
import { routeByRules } from "../lib/router/rules";
import { routeByClassifier } from "../lib/router/classifier";
import liveWeights from "../lib/router/weights.json";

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
      classifier_version: liveWeights.version,
    }) + "\n",
  );
}
