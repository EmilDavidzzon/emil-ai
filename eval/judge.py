"""Step 2: blind pairwise judging of each cheaper answer against Opus's answer.

For every prompt and each cheaper tier (Haiku, Sonnet), the judge sees the two
answers as "A" and "B" and picks the better one or a tie. Every pair is judged
twice with the order swapped, which cancels position bias. Output:
data/judgments.jsonl (every run, each row tagged with its judge model and
criterion) and data/labels.jsonl (labels from this run's judge model and
criterion only).

Criteria (--criterion):
  material  (default) A or B only if one reply is materially better for the user:
            correct where the other is wrong, or it covers something the user
            needs that the other misses. Differences in style, length, formatting
            or unrequested extra detail are a tie. Measures "good enough".
  strict    a winner on any difference. Measures "as good as Opus in every
            respect", so a correct but shorter or plainer answer loses.

Scoring per pair: cheap answer wins = 1, tie = 0.5, loses = 0, averaged over both
orders. A cheap answer is "as good as Opus" when that average is >= 0.5, i.e. it
didn't lose on balance.

Known bias: an Opus judge may prefer Opus-style answers (self-preference). That
makes the eval conservative about cheaper models. Check it with agreement.py.

    python judge.py                                   # material criterion
    python judge.py --criterion strict
    python judge.py --judge-model claude-sonnet-5-5   # a different judge, to test robustness
"""

import argparse
import json
import random
from collections import Counter

from common import (
    DATA,
    TIERS,
    build_labels,
    cost_usd,
    criterion_of,
    message_text,
    order_disagreement,
    read_jsonl,
    run_batch,
    usage_dict,
    write_jsonl,
)

JUDGE_MAX_TOKENS = 2000  # 600 was too few: on hard prompts the judge ran out before finishing its verdict

STRICT_SYSTEM = """You are an impartial expert evaluator. A user sent a message to an AI assistant and two different assistants replied. Decide which reply serves the user better.

Judge on: correctness first, then whether it fully does what was asked, then clarity and usefulness. Do not reward length for its own sake: a shorter reply that is correct and complete is as good as or better than a longer one. Do not favour either position. If the replies are about equally good for this user, say "tie"."""

MATERIAL_SYSTEM = """You are an impartial expert evaluator. A user sent a message to an AI assistant and two different assistants replied. Decide whether either reply is materially better for this user.

Pick A or B only if one reply is materially better for this user, meaning it is correct where the other is wrong, or it covers something the user needs that the other misses. Differences in style, length, formatting, or extra detail the user didn't ask for are not material: if those are the only differences, say "tie". Do not favour either position."""

# criterion -> (system prompt, closing question)
JUDGE_PROMPTS = {
    "material": (MATERIAL_SYSTEM, "Is either reply materially better for this user: A, B, or tie?"),
    "strict": (STRICT_SYSTEM, "Which reply serves the user better: A, B, or tie?"),
}

SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "Two or three sentences."},
        "winner": {"type": "string", "enum": ["A", "B", "tie"]},
    },
    "required": ["reasoning", "winner"],
    "additionalProperties": False,
}


def judge_prompt(user_prompt: str, a: str, b: str, question: str) -> str:
    return (
        f"<user_message>\n{user_prompt}\n</user_message>\n\n"
        f"<reply_A>\n{a}\n</reply_A>\n\n"
        f"<reply_B>\n{b}\n</reply_B>\n\n"
        f"{question}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default=TIERS[2]["id"])
    ap.add_argument("--criterion", choices=list(JUDGE_PROMPTS), default="material",
                    help="material: only correctness or missing substance decides (default). "
                         "strict: any difference decides.")
    args = ap.parse_args()
    system, question = JUDGE_PROMPTS[args.criterion]

    prompts = {p["id"]: p for p in read_jsonl(DATA / "prompts.jsonl")}
    answers: dict[tuple[str, int], dict] = {(r["id"], r["tier"]): r for r in read_jsonl(DATA / "answers.jsonl")}
    out_path = DATA / "judgments.jsonl"
    existing = read_jsonl(out_path)
    for j in existing:
        j["criterion"] = criterion_of(j)  # store it on every row; untagged rows are from the strict prompt
    done = {
        (j["id"], j["tier"], j["order"])
        for j in existing
        if j["judge_model"] == args.judge_model and j["criterion"] == args.criterion
    }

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
                            "max_tokens": JUDGE_MAX_TOKENS,
                            "system": system,
                            "messages": [{"role": "user", "content": judge_prompt(p["prompt"], a, b, question)}],
                            "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
                        },
                    }
                )

    rows = list(existing)
    if requests:
        results = run_batch(requests, f"judgments_{args.criterion}")
        judge_tier = next((t for t, s in TIERS.items() if s["id"] == args.judge_model), 2)
        for custom_id, msg in results.items():
            pid, t, order = custom_id.split("__")
            tier = int(t[1:])
            try:
                verdict = json.loads(message_text(msg))
            except json.JSONDecodeError:
                print(f"Unparseable verdict for {custom_id} (stop reason: {msg.stop_reason}), skipping")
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
                    "criterion": args.criterion,
                    "winner": w,
                    "cheap_score": score,
                    "reasoning": verdict["reasoning"],
                    "judge_cost_usd": cost_usd(judge_tier, usage_dict(msg)),
                }
            )
    else:
        print(f"All pairs already judged with the {args.criterion} criterion.")
    write_jsonl(out_path, rows)

    # Labels from this judge model and criterion only.
    labels, by_pair = build_labels(rows, prompts, args.judge_model, args.criterion)
    write_jsonl(DATA / "labels.jsonl", labels)

    n = len(labels)
    answered = sum(1 for pid in prompts if all((pid, t) in answers for t in (0, 1, 2)))
    if n < answered:
        print(f"{answered - n} prompts have no label yet because a verdict is missing; rerun to retry them.")
    if n:
        c = Counter(l["min_tier"] for l in labels)
        print(f"{n} labelled prompts ({args.criterion} criterion). "
              f"Cheapest sufficient model: Haiku {c[0]}, Sonnet {c[1]}, Opus {c[2]}")
        # Position-bias check: how often did the two orders disagree?
        flips, pairs = order_disagreement(by_pair)
        print(f"Order disagreement on {flips}/{pairs} pairs, {args.criterion} criterion "
              f"(high values mean the judge is noisy).")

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
