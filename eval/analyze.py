"""Step 5: compare routing strategies on cost and quality, with bootstrap CIs.

Writes results/summary.json (read by the app's /results page) and
results/frontier.png (for the README).

Quality = share of prompts where the chosen model's answer was judged at least as
good as Opus's. Cost = actual token cost of the chosen answers (plus the LLM
router's own cost), relative to always using Opus.
"""

import json
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from common import DATA, REPO, RESULTS, read_jsonl
from train_router import route

B = 2000
rng = np.random.default_rng(42)


def main() -> None:
    prompts = {p["id"]: p for p in read_jsonl(DATA / "prompts.jsonl")}
    labels = {r["id"]: r for r in read_jsonl(DATA / "labels.jsonl")}
    feats = {r["id"]: r for r in read_jsonl(DATA / "features.jsonl")}
    cv = {r["id"]: r for r in read_jsonl(DATA / "cv_predictions.jsonl")}
    llm = {r["id"]: r for r in read_jsonl(DATA / "llm_routes.jsonl")}
    answers = defaultdict(dict)
    for a in read_jsonl(DATA / "answers.jsonl"):
        answers[a["id"]][a["tier"]] = a["cost_usd"]
    weights = json.loads((REPO / "lib" / "router" / "weights.json").read_text())

    ids = [i for i in labels if i in feats and len(answers[i]) == 3]
    if not ids:
        raise SystemExit("Nothing to analyze yet.")
    n = len(ids)
    ok = np.array([[labels[i]["ok"][str(t)] for t in (0, 1, 2)] for i in ids], dtype=float)
    cost = np.array([[answers[i][t] for t in (0, 1, 2)] for i in ids])
    min_tier = np.array([labels[i]["min_tier"] for i in ids])

    strategies: list[tuple[str, str, np.ndarray, np.ndarray]] = []  # key, name, choice, extra cost
    zero = np.zeros(n)
    strategies.append(("always_haiku", "Always Haiku", np.zeros(n, int), zero))
    strategies.append(("always_sonnet", "Always Sonnet", np.ones(n, int), zero))
    strategies.append(("always_opus", "Always Opus", np.full(n, 2), zero))
    strategies.append(("rules", "Rules", np.array([feats[i]["rules_tier"] for i in ids]), zero))
    if weights.get("trained") and all(i in cv for i in ids):
        t = weights["thresholds"]
        p_up = np.array([cv[i]["p_up"] for i in ids])
        p_opus = np.array([cv[i]["p_opus"] for i in ids])
        strategies.append(("classifier", "Classifier", route(p_up, p_opus, t["up"], t["opus"]), zero))
    if all(i in llm for i in ids):
        strategies.append(("llm", "LLM router", np.array([llm[i]["tier"] for i in ids]),
                           np.array([llm[i]["router_cost_usd"] for i in ids])))
    strategies.append(("oracle", "Oracle", min_tier, zero))

    idx = np.arange(n)
    boot = rng.integers(0, n, size=(B, n))
    opus_total_boot = cost[boot, 2].sum(axis=1)

    out = []
    for key, name, choice, extra in strategies:
        per_ok = ok[idx, choice]
        per_cost = cost[idx, choice] + extra
        q = per_ok.mean()
        c = per_cost.sum() / cost[:, 2].sum()
        q_b = per_ok[boot].mean(axis=1)
        c_b = per_cost[boot].sum(axis=1) / opus_total_boot
        row = {
            "key": key,
            "name": name,
            "quality": round(float(q), 4),
            "cost_rel": round(float(c), 4),
            "mix": {str(t): round(float((choice == t).mean()), 4) for t in (0, 1, 2)},
        }
        if key not in ("always_opus",):
            row["quality_ci"] = [round(float(np.percentile(q_b, 2.5)), 4), round(float(np.percentile(q_b, 97.5)), 4)]
        if key not in ("always_opus",):
            row["cost_rel_ci"] = [round(float(np.percentile(c_b, 2.5)), 4), round(float(np.percentile(c_b, 97.5)), 4)]
        out.append(row)

    head = next((s for s in out if s["key"] == "classifier"), next(s for s in out if s["key"] == "rules"))
    judge_model = labels[ids[0]].get("judge_model")
    summary = {
        "status": "done",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_prompts": n,
        "judge_model": judge_model,
        "quality_definition": "Share of prompts where the routed model's answer was judged at least as good as "
                              "Opus's answer (blind, pairwise, both orders).",
        "router_version": weights.get("version"),
        "strategies": out,
        "headline": {
            "name": head["name"].lower(),
            "cost_saved": round(1 - head["cost_rel"], 4),
            "quality": head["quality"],
            "quality_ci": head.get("quality_ci", [head["quality"], head["quality"]]),
        },
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"{n} prompts\n")
    print(f"{'strategy':16s} {'cost vs Opus':>13s} {'as good as Opus':>16s}   95% CI")
    for s in out:
        ci = s.get("quality_ci")
        ci_s = f"{ci[0]:.0%} to {ci[1]:.0%}" if ci else ""
        print(f"{s['name']:16s} {s['cost_rel']:>13.1%} {s['quality']:>16.1%}   {ci_s}")

    # Where does the router fail? Quality by category for the headline strategy.
    choice = next(c for k, _, c, _ in strategies if k == head["key"])
    by_cat = defaultdict(list)
    for i, pid in enumerate(ids):
        by_cat[prompts.get(pid, {}).get("category", "?")].append(ok[i, choice[i]])
    print(f"\n{head['name']} quality by category:")
    for cat, v in sorted(by_cat.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {cat:12s} {np.mean(v):5.0%}  (n={len(v)})")

    plot(out)
    print(f"\nWrote {RESULTS / 'summary.json'} and {RESULTS / 'frontier.png'}")


def plot(out) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"always_haiku": "#1f7f59", "always_sonnet": "#a26f0c", "always_opus": "#5a3ea6"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    sweep = read_jsonl(DATA / "threshold_sweep.jsonl")
    if sweep:
        pts = sorted((s["cost_rel"], s["quality"]) for s in sweep)
        frontier, best_q = [], -1
        for c, q in pts:
            if q > best_q:
                frontier.append((c, q))
                best_q = q
        ax.plot(*zip(*frontier), color="#18202b", alpha=0.35, linewidth=2, label="Classifier, all thresholds")
    for s in out:
        marker = "s" if s["key"] in colors else "o"
        ax.scatter(s["cost_rel"], s["quality"], s=60, marker=marker,
                   color=colors.get(s["key"], "#18202b"), zorder=3, edgecolor="white", linewidth=1.5)
        if "quality_ci" in s:
            ax.plot([s["cost_rel"]] * 2, s["quality_ci"], color="#18202b", alpha=0.35, linewidth=2)
        ax.annotate(s["name"], (s["cost_rel"], s["quality"]), xytext=(8, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Cost, as a share of always using Opus")
    ax.set_ylabel("Answers judged as good as Opus")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlim(-0.02, 1.08)
    ax.grid(axis="y", color="#d6dbd4")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if sweep:
        ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "frontier.png")


if __name__ == "__main__":
    main()
