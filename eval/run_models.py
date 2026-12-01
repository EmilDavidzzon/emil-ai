"""Step 1: answer every eval prompt with Haiku, Sonnet and Opus.

Uses the Message Batches API (half price). Output: data/answers.jsonl, one row per
(prompt, tier) with the answer text, token usage and cost at standard list price.

    python run_models.py            # all prompts not answered yet
    python run_models.py --limit 10 # smoke test
"""

import argparse
from pathlib import Path

from common import DATA, SYSTEM, TIERS, cost_usd, message_text, read_jsonl, run_batch, usage_dict, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(DATA / "prompts.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    prompts = read_jsonl(Path(args.prompts))
    if args.limit:
        prompts = prompts[: args.limit]

    out_path = DATA / "answers.jsonl"
    existing = read_jsonl(out_path)
    done = {(r["id"], r["tier"]) for r in existing}

    requests = []
    for p in prompts:
        for tier, spec in TIERS.items():
            if (p["id"], tier) in done:
                continue
            requests.append(
                {
                    "custom_id": f"{p['id']}__t{tier}",
                    "params": {
                        "model": spec["id"],
                        "max_tokens": spec["max_tokens"],
                        "system": SYSTEM,
                        "messages": [{"role": "user", "content": p["prompt"]}],
                    },
                }
            )

    if not requests:
        print("Nothing to do: every prompt already has all three answers.")
        return

    results = run_batch(requests, "answers")
    rows = list(existing)
    for custom_id, msg in results.items():
        pid, t = custom_id.rsplit("__t", 1)
        tier = int(t)
        usage = usage_dict(msg)
        rows.append(
            {
                "id": pid,
                "tier": tier,
                "model": TIERS[tier]["id"],
                "text": message_text(msg),
                "stop_reason": msg.stop_reason,
                "usage": usage,
                "cost_usd": cost_usd(tier, usage),
            }
        )
    write_jsonl(out_path, rows)
    spent = sum(cost_usd(r["tier"], r["usage"]) for r in rows) * 0.5
    print(f"Saved {len(rows)} answers to {out_path}. Approximate batch spend so far: ${spent:.2f}")


if __name__ == "__main__":
    main()
