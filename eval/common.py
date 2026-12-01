"""Shared helpers for the offline evaluation.

Pricing comes from lib/pricing.json (the same file the app uses), so cost numbers
in the eval and in the live app can never disagree.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PRICING = json.loads((REPO / "lib" / "pricing.json").read_text())
TIERS = {t["tier"]: t for t in PRICING["tiers"]}
TIER_NAMES = {0: "haiku", 1: "sonnet", 2: "opus"}
BASELINE = PRICING["baseline_tier"]

# The app's system prompt, so eval answers match what users see.
SYSTEM = "You are Emil.ai, a helpful assistant. Be direct and concise. Use Markdown when it helps readability."


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cost_usd(tier: int, usage: dict[str, int]) -> float:
    """Standard (non-batch) list price, matching lib/models.ts costUsd."""
    spec = TIERS[tier]
    read = usage.get("cache_read_input_tokens") or 0
    write = usage.get("cache_creation_input_tokens") or 0
    prompt_tokens = usage["input_tokens"] + read + write
    rates = spec["rates"]
    lc = spec.get("long_context")
    if lc and prompt_tokens > lc["threshold_tokens"]:
        rates = lc["rates"]
    return (
        usage["input_tokens"] * rates["input"]
        + usage["output_tokens"] * rates["output"]
        + read * rates["cache_read"]
        + write * rates["cache_write"]
    ) / 1_000_000


def client():
    import anthropic

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Set ANTHROPIC_API_KEY (use a key from the Console org linked to your Max plan).")
    return anthropic.Anthropic()


def run_batch(requests: list[dict[str, Any]], label: str, poll_seconds: int = 20) -> dict[str, Any]:
    """Submit a Message Batch (50% cheaper than live calls), wait, return {custom_id: message}.

    Batches usually finish within minutes, at most 24 hours. The batch id is saved so
    a crashed script can resume with --resume.
    """
    c = client()
    state_file = DATA / f"{label}.batch.json"
    if state_file.exists():
        batch_id = json.loads(state_file.read_text())["id"]
        print(f"[{label}] resuming batch {batch_id}")
    else:
        batch = c.messages.batches.create(requests=requests)
        batch_id = batch.id
        state_file.write_text(json.dumps({"id": batch_id, "n": len(requests)}))
        print(f"[{label}] submitted batch {batch_id} with {len(requests)} requests")

    while True:
        b = c.messages.batches.retrieve(batch_id)
        counts = b.request_counts
        print(
            f"[{label}] {b.processing_status}: {counts.succeeded} ok, {counts.errored} errored, "
            f"{counts.processing} processing"
        )
        if b.processing_status == "ended":
            break
        time.sleep(poll_seconds)

    out: dict[str, Any] = {}
    for r in c.messages.batches.results(batch_id):
        if r.result.type == "succeeded":
            out[r.custom_id] = r.result.message
        else:
            print(f"[{label}] {r.custom_id} failed: {r.result.type}")
    state_file.unlink(missing_ok=True)
    return out


def message_text(msg: Any) -> str:
    return "".join(b.text for b in msg.content if b.type == "text")


def usage_dict(msg: Any) -> dict[str, int]:
    u = msg.usage
    return {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_read_input_tokens": u.cache_read_input_tokens or 0,
        "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
    }


# Judging criteria (see judge.py). Rows written before the criterion existed used
# the strict prompt, so a row without one counts as strict.
CRITERIA = ("material", "strict")


def criterion_of(judgment: dict[str, Any]) -> str:
    return judgment.get("criterion", "strict")


def build_labels(
    judgments: list[dict[str, Any]], prompt_ids: Iterable[str], judge_model: str, criterion: str
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], list[float]]]:
    """Labels from one judge model and one criterion only.

    A cheap tier is "as good as Opus" when its score averaged over both orders is
    >= 0.5. A prompt gets a label only when both cheap tiers have both orders.
    Returns (labels, scores per (prompt, tier) pair).
    """
    by_pair: dict[tuple[str, int], list[float]] = {}
    for j in judgments:
        if j["judge_model"] == judge_model and criterion_of(j) == criterion:
            by_pair.setdefault((j["id"], j["tier"]), []).append(j["cheap_score"])

    labels = []
    for pid in prompt_ids:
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
        labels.append(
            {
                "id": pid,
                "ok": {str(k): v for k, v in ok.items()},
                "scores": {str(k): v for k, v in scores.items()},
                "min_tier": 0 if ok[0] else 1 if ok[1] else 2,
                "judge_model": judge_model,
                "criterion": criterion,
            }
        )
    return labels, by_pair


def order_disagreement(by_pair: dict[tuple[str, int], list[float]]) -> tuple[int, int]:
    """(pairs whose two orders disagree, pairs judged in both orders)."""
    complete = [s for s in by_pair.values() if len(s) == 2]
    return sum(1 for s in complete if s[0] != s[1]), len(complete)
