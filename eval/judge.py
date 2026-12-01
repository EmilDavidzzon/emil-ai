"""Step 2: blind pairwise judging of each cheaper answer against Opus's answer.

For every prompt and each cheaper tier (Haiku, Sonnet), the judge sees the two
answers as "A" and "B" and picks the better one or a tie. Every pair is judged
twice with the order swapped, which cancels position bias. Output:
data/judgments.jsonl and data/labels.jsonl.

Scoring per pair: cheap answer wins = 1, tie = 0.5, loses = 0, averaged over both
orders. A cheap answer is "as good as Opus" when that average is >= 0.5, i.e. it
didn't lose on balance.

Known bias: an Opus judge may prefer Opus-style answers (self-preference). That
makes the eval conservative about cheaper models. Check it with agreement.py.

    python judge.py
    python judge.py --judge-model claude-sonnet-5-5   # a different judge, to test robustness
"""

import argparse
import json
import random

from common import DATA, TIERS, cost_usd, read_jsonl, run_batch, usage_dict, write_jsonl, message_text

JUDGE_SYSTEM = """You are an impartial expert evaluator. A user sent a message to an AI assistant and two different assistants replied. Decide which reply serves the user better.

Judge on: correctness first, then whether it fully does what was asked, then clarity and usefulness. Do not reward length for its own sake: a shorter reply that is correct and complete is as good as or better than a longer one. Do not favour either position. If the replies are about equally good for this user, say "tie"."""

SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "Two or three sentences."},
        "winner": {"type": "string", "enum": ["A", "B", "tie"]},
    },
    "required": ["reasoning", "winner"],
    "additionalProperties": False,
}


def judge_prompt(user_prompt: str, a: str, b: str) -> str:
    return (
        f"<user_message>\n{user_prompt}\n</user_message>\n\n"
        f"<reply_A>\n{a}\n</reply_A>\n\n"
        f"<reply_B>\n{b}\n</reply_B>\n\n"
        "Which reply serves the user better: A, B, or tie?"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default=TIERS[2]["id"])
    args = ap.parse_args()

    prompts = {p["id"]: p for p in read_jsonl(DATA / "prompts.jsonl")}
    answers: dict[tuple[str, int], dict] = {(r["id"], r["tier"]): r for r in read_jsonl(DATA / "answers.jsonl")}
    out_path = DATA / "judgments.jsonl"
    existing = read_jsonl(out_path)
    done = {(j["id"], j["tier"], j["order"]) for j in existing if j["judge_model"] == args.judge_model}

    requests = []
    for pid, p in prompts.items():
        if (pid, 2) not in answers:
            continue
        for tier in (0, 1):
            if (pid, tier) not in answers:
                continue
            cheap, opus = answers[(pid, tier)]["text"], answers[(pid, 2)]["text"]
            for order in ("cheap_first", "opus_first"):
                if (pid, tier, order) in done:
                    continue
                a, b = (cheap, opus) if order == "cheap_first" else (opus, cheap)
                requests.append(
                    {
                        "custom_id": f"{pid}__t{tier}__{order}",
                        "params": {
                            "model": args.judge_model,
                            "max_tokens": 600,
                            "system": JUDGE_SYSTEM,
                            "messages": [{"role": "user", "content": judge_prompt(p["prompt"], a, b)}],
                            "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
                        },
                    }
                )

    rows = list(existing)
    if requests:
        results = run_batch(requests, "judgments")
        judge_tier = next((t for t, s in TIERS.items() if s["id"] == args.judge_model), 2)
        for custom_id, msg in results.items():
            pid, t, order = custom_id.split("__")
            tier = int(t[1:])
            try:
                verdict = json.loads(message_text(msg))
            except json.JSONDecodeError:
                print(f"Unparseable verdict for {custom_id}, skipping")
                continue
            w = verdict["winner"]
            cheap_label = "A" if order == "cheap_first" else "B"
            score = 0.5 if w == "tie" else (1.0 if w == cheap_label else 0.0)
            rows.append(
                {
                    "id": pid,
                    "tier": tier,
                    "order": order,
                    "judge_model": args.judge_model,
                    "winner": w,
                    "cheap_score": score,
                    "reasoning": verdict["reasoning"],
                    "judge_cost_usd": cost_usd(judge_tier, usage_dict(msg)),
                }
            )
        write_jsonl(out_path, rows)
    else:
        print("All pairs already judged.")

    # Labels: for each prompt, which tiers are "as good as Opus", and the cheapest such tier.
    by_pair: dict[tuple[str, int], list[float]] = {}
    for j in rows:
        if j["judge_model"] == args.judge_model:
            by_pair.setdefault((j["id"], j["tier"]), []).append(j["cheap_score"])

    labels = []
    for pid in prompts:
        ok = {2: True}
        scores = {}
        complete = True
        for tier in (0, 1):
            s = by_pair.get((pid, tier))
            if not s or len(s) < 2:
                complete = False
                break
            scores[tier] = sum(s) / len(s)
            ok[tier] = scores[tier] >= 0.5
        if not complete:
            continue
        min_tier = 0 if ok[0] else 1 if ok[1] else 2
        labels.append(
            {
                "id": pid,
                "ok": {str(k): v for k, v in ok.items()},
                "scores": {str(k): v for k, v in scores.items()},
                "min_tier": min_tier,
                "judge_model": args.judge_model,
            }
        )
    write_jsonl(DATA / "labels.jsonl", labels)

    n = len(labels)
    if n:
        from collections import Counter

        c = Counter(l["min_tier"] for l in labels)
        print(f"{n} labelled prompts. Cheapest sufficient model: Haiku {c[0]}, Sonnet {c[1]}, Opus {c[2]}")
        # Position-bias check: how often did the two orders disagree?
        flips = sum(1 for s in by_pair.values() if len(s) == 2 and s[0] != s[1])
        print(f"Order disagreement on {flips}/{len(by_pair)} pairs (high values mean the judge is noisy).")

        # Sample for human checking.
        rng = random.Random(7)
        sample = rng.sample(labels, min(30, n))
        with (DATA / "human_sample.csv").open("w") as f:
            f.write("id,tier,judge_ok,your_ok\n")
            for l in sample:
                for tier in (0, 1):
                    f.write(f"{l['id']},{tier},{int(l['ok'][str(tier)])},\n")
        print("Wrote data/human_sample.csv: fill in your_ok (1/0) after reading the answers, then run agreement.py")


if __name__ == "__main__":
    main()
