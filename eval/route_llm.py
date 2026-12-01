"""Step 3 (optional baseline): ask the LLM router (Haiku) to route every eval prompt.

Uses the same system prompt and schema as lib/router/llm.ts. Output:
data/llm_routes.jsonl with the chosen tier and the router's own cost.
"""

import json
import re
from pathlib import Path

from common import DATA, REPO, TIERS, cost_usd, message_text, read_jsonl, run_batch, usage_dict, write_jsonl

TIER_OF = {"haiku": 0, "sonnet": 1, "opus": 2}


def load_router_prompt() -> tuple[str, dict]:
    """Read the router system prompt and schema straight from the TypeScript source."""
    src = (REPO / "lib" / "router" / "llm.ts").read_text()
    system = re.search(r"const ROUTER_SYSTEM = `(.*?)`;", src, re.S).group(1)
    schema = {
        "type": "object",
        "properties": {
            "tier": {"type": "string", "enum": ["haiku", "sonnet", "opus"]},
            "reason": {"type": "string", "description": "At most 12 words."},
        },
        "required": ["tier", "reason"],
        "additionalProperties": False,
    }
    return system, schema


def main() -> None:
    system, schema = load_router_prompt()
    prompts = read_jsonl(DATA / "prompts.jsonl")
    out_path = DATA / "llm_routes.jsonl"
    existing = read_jsonl(out_path)
    done = {r["id"] for r in existing}

    requests = [
        {
            "custom_id": p["id"],
            "params": {
                "model": TIERS[0]["id"],
                "max_tokens": 100,
                "system": system,
                "messages": [{"role": "user", "content": f"<message>\n{p['prompt'][:8000]}\n</message>"}],
                "output_config": {"format": {"type": "json_schema", "schema": schema}},
            },
        }
        for p in prompts
        if p["id"] not in done
    ]
    if not requests:
        print("All prompts already routed.")
        return

    rows = list(existing)
    for pid, msg in run_batch(requests, "llm_routes").items():
        try:
            tier = TIER_OF[json.loads(message_text(msg))["tier"]]
        except (json.JSONDecodeError, KeyError):
            tier = 1
        rows.append({"id": pid, "tier": tier, "router_cost_usd": cost_usd(0, usage_dict(msg))})
    write_jsonl(out_path, rows)
    print(f"Routed {len(rows)} prompts.")


if __name__ == "__main__":
    main()
