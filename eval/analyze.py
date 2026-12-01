"""Step 5: compare routing strategies on cost and quality, with bootstrap CIs.

Writes results/summary.json (read by the app's /results page) and
results/frontier.png (for the README).

Quality = share of prompts where the chosen model's answer was judged at least as
good as Opus's. It is reported under every judging criterion found in
data/judgments.jsonl (material and strict), all on the same answers; material is
the headline. Cost = actual token cost of the chosen answers (plus the LLM
router's own cost), relative to always using Opus.

Strategies:
  Classifier (live)     the weights in lib/router/weights.json, i.e. what the site
                        runs (current_classifier_tier from features.jsonl). Only
                        shown while those are the hand-set weights: once trained
                        weights are live they were fit on these same prompts, so
                        scoring them here would be in-sample and optimistic.
  Classifier (trained)  the last train_router.py fit, scored on out-of-fold
                        predictions with its chosen thresholds, whether or not it
                        was written to weights.json. When it is the live router,
                        this is the headline.
"""

import json
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from common import CRITERIA, DATA, REPO, RESULTS, TIERS, build_labels, criterion_of, read_jsonl
from train_router import route

B = 2000
rng = np.random.default_rng(42)

QUALITY_DEFINITIONS = {
    "material": "Share of prompts where the routed model's answer was not materially worse than Opus's: a judge "
                "picks a winner only for correctness or for substance the user needs, and treats differences in "
                "style, length or formatting as a tie (blind, pairwise, both orders).",
    "strict": "Share of prompts where the routed model's answer was judged at least as good as Opus's answer, "
              "with a winner picked on any difference (blind, pairwise, both orders).",
}


def main() -> None:
    prompts = {p["id"]: p for p in read_jsonl(DATA / "prompts.jsonl")}
    judgments = read_jsonl(DATA / "judgments.jsonl")
    current_labels = read_jsonl(DATA / "labels.jsonl")
    judge_model = current_labels[0]["judge_model"] if current_labels else TIERS[2]["id"]
    criteria = [c for c in CRITERIA
                if any(j["judge_model"] == judge_model and criterion_of(j) == c for j in judgments)]
    if not criteria:
        raise SystemExit("No judgments yet. Run judge.py first.")
    headline_criterion = criteria[0]  # material when it has been judged

    labels = {c: {l["id"]: l for l in build_labels(judgments, prompts, judge_model, c)[0]} for c in criteria}
    feats = {r["id"]: r for r in read_jsonl(DATA / "features.jsonl")}
    cv = {r["id"]: r for r in read_jsonl(DATA / "cv_predictions.jsonl")}
    llm = {r["id"]: r for r in read_jsonl(DATA / "llm_routes.jsonl")}
    answers = defaultdict(dict)
    for a in read_jsonl(DATA / "answers.jsonl"):
        answers[a["id"]][a["tier"]] = a["cost_usd"]
    weights = json.loads((REPO / "lib" / "router" / "weights.json").read_text())
    train_path = DATA / "train_summary.json"
    train = json.loads(train_path.read_text()) if train_path.exists() else None

    # The live row must describe the weights the site runs on.
    stale = {r.get("classifier_version") for r in feats.values()} - {weights.get("version")}
    if stale:
        raise SystemExit(f"data/features.jsonl was computed with router weights {sorted(map(str, stale))}, but "
                         f"lib/router/weights.json is {weights.get('version')}. Rerun: "
                         "(cd .. && npm run -s features -- eval/data/prompts.jsonl > eval/data/features.jsonl)")

    # Same prompts under every criterion, so the criteria are compared on the same answers.
    ids = [i for i in prompts
           if all(i in labels[c] for c in criteria) and i in feats and len(answers[i]) == 3]
    if not ids:
        raise SystemExit("Nothing to analyze yet.")
    n = len(ids)
    cost = np.array([[answers[i][t] for t in (0, 1, 2)] for i in ids])

    # Are the live weights the last train_router.py fit? Then its cross-validated row
    # is the honest measure of the live router, and the live row would be in-sample.
    have_cv = bool(train) and all(i in cv for i in ids)
    live_is_cv_fit = bool(weights.get("trained")) and have_cv and train.get("version") == weights.get("version")

    zero = np.zeros(n)
    choices: list[tuple[str, str, np.ndarray | None, np.ndarray]] = [  # key, name, choice (None = oracle), extra cost
        ("always_haiku", "Always Haiku", np.zeros(n, int), zero),
        ("always_sonnet", "Always Sonnet", np.ones(n, int), zero),
        ("always_opus", "Always Opus", np.full(n, 2), zero),
        ("rules", "Rules", np.array([feats[i]["rules_tier"] for i in ids]), zero),
    ]
    if not live_is_cv_fit:
        choices.append(("classifier_live",
                        "Classifier (live, in-sample)" if weights.get("trained") else "Classifier (live)",
                        np.array([feats[i]["current_classifier_tier"] for i in ids]), zero))
    if have_cv:
        t = train["thresholds"]
        p_up = np.array([cv[i]["p_up"] for i in ids])
        p_opus = np.array([cv[i]["p_opus"] for i in ids])
        choices.append(("classifier", "Classifier (trained)", route(p_up, p_opus, t["up"], t["opus"]), zero))
    if all(i in llm for i in ids):
        choices.append(("llm", "LLM router", np.array([llm[i]["tier"] for i in ids]),
                        np.array([llm[i]["router_cost_usd"] for i in ids])))
    choices.append(("oracle", "Oracle", None, zero))

    # Headline: the router the site runs, measured out of sample where possible.
    if live_is_cv_fit:
        head_key, head_name = "classifier", "trained classifier"
    elif weights.get("trained"):
        head_key, head_name = "classifier_live", "trained classifier (in-sample)"
    else:
        head_key, head_name = "classifier_live", "hand-set classifier"

    idx = np.arange(n)
    boot = rng.integers(0, n, size=(B, n))  # shared by every strategy and criterion
    opus_total_boot = cost[boot, 2].sum(axis=1)

    per_criterion: dict[str, list[dict]] = {}
    chosen_by_criterion: dict[str, dict[str, np.ndarray]] = {}
    for crit in criteria:
        ok = np.array([[labels[crit][i]["ok"][str(t)] for t in (0, 1, 2)] for i in ids], dtype=float)
        min_tier = np.array([labels[crit][i]["min_tier"] for i in ids])
        out, chosen = [], {}
        for key, name, choice, extra in choices:
            choice = min_tier if choice is None else choice
            chosen[key] = choice
            per_ok = ok[idx, choice]
            per_cost = cost[idx, choice] + extra
            q_b = per_ok[boot].mean(axis=1)
            c_b = per_cost[boot].sum(axis=1) / opus_total_boot
            row = {
                "key": key,
                "name": name,
                "quality": round(float(per_ok.mean()), 4),
                "cost_rel": round(float(per_cost.sum() / cost[:, 2].sum()), 4),
                "mix": {str(t): round(float((choice == t).mean()), 4) for t in (0, 1, 2)},
            }
            if key != "always_opus":
                row["quality_ci"] = [round(float(np.percentile(q_b, 2.5)), 4), round(float(np.percentile(q_b, 97.5)), 4)]
                row["cost_rel_ci"] = [round(float(np.percentile(c_b, 2.5)), 4), round(float(np.percentile(c_b, 97.5)), 4)]
            out.append(row)
        per_criterion[crit] = out
        chosen_by_criterion[crit] = {"ok": ok}

    def headline(rows: list[dict]) -> dict:
        h = next(s for s in rows if s["key"] == head_key)
        return {
            "name": head_name,
            "cost_saved": round(1 - h["cost_rel"], 4),
            "quality": h["quality"],
            "quality_ci": h.get("quality_ci", [h["quality"], h["quality"]]),
        }

    summary = {
        "status": "done",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_prompts": n,
        "judge_model": judge_model,
        "criterion": headline_criterion,
        "quality_definition": QUALITY_DEFINITIONS[headline_criterion],
        "router_version": weights.get("version"),
        "strategies": per_criterion[headline_criterion],
        "headline": headline(per_criterion[headline_criterion]),
        "criteria": {
            c: {
                "quality_definition": QUALITY_DEFINITIONS[c],
                "strategies": per_criterion[c],
                "headline": headline(per_criterion[c]),
            }
            for c in criteria
        },
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"{n} prompts, judged by {judge_model}")
    for crit in criteria:
        print(f"\n{crit} criterion{' (headline)' if crit == headline_criterion else ''}")
        print(f"{'strategy':28s} {'cost vs Opus':>13s} {'as good as Opus':>16s}   95% CI")
        for s in per_criterion[crit]:
            ci = s.get("quality_ci")
            ci_s = f"{ci[0]:.0%} to {ci[1]:.0%}" if ci else ""
            print(f"{s['name']:28s} {s['cost_rel']:>13.1%} {s['quality']:>16.1%}   {ci_s}")

    # Where does the headline router fail? Quality by category, headline criterion.
    ok = chosen_by_criterion[headline_criterion]["ok"]
    choice = next(c for k, _, c, _ in choices if k == head_key)
    by_cat = defaultdict(list)
    for i, pid in enumerate(ids):
        by_cat[prompts.get(pid, {}).get("category", "?")].append(ok[i, choice[i]])
    print(f"\n{head_name[0].upper() + head_name[1:]} quality by category ({headline_criterion} criterion):")
    for cat, v in sorted(by_cat.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {cat:12s} {np.mean(v):5.0%}  (n={len(v)})")

    sweep_matches = train is not None and train.get("criterion") == headline_criterion
    plot(per_criterion[headline_criterion], headline_criterion, sweep_matches)
    print(f"\nWrote {RESULTS / 'summary.json'} and {RESULTS / 'frontier.png'}")


def place_labels(fig, ax, points) -> None:
    """Direct labels that don't overlap each other or the markers.

    Tries a few offsets around each point and keeps the first whose box is clear.
    """
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    taken = []
    for x, y, _ in points:
        px, py = ax.transData.transform((x, y))
        taken.append(Bbox.from_extents(px - 7, py - 7, px + 7, py + 7))
    offsets = [(8, 4, "left", "bottom"), (8, -4, "left", "top"), (-8, 4, "right", "bottom"),
               (-8, -4, "right", "top"), (8, 16, "left", "bottom"), (8, -16, "left", "top"),
               (-8, 16, "right", "bottom"), (-8, -16, "right", "top")]
    for x, y, text in points:
        for dx, dy, ha, va in offsets:
            ann = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                              fontsize=9, ha=ha, va=va)
            box = ann.get_window_extent(renderer).expanded(1.04, 1.2)
            inside = fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
            if inside and not any(box.overlaps(t) for t in taken):
                taken.append(box)
                break
            ann.remove()
        else:  # nothing clear: fall back to the first offset
            ann = ax.annotate(text, (x, y), xytext=(8, 4), textcoords="offset points", fontsize=9)
            taken.append(ann.get_window_extent(renderer))


def plot(out, criterion: str, with_sweep: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"always_haiku": "#1f7f59", "always_sonnet": "#a26f0c", "always_opus": "#5a3ea6"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    sweep = read_jsonl(DATA / "threshold_sweep.jsonl") if with_sweep else []
    if sweep:
        pts = sorted((s["cost_rel"], s["quality"]) for s in sweep)
        frontier, best_q = [], -1
        for c, q in pts:
            if q > best_q:
                frontier.append((c, q))
                best_q = q
        ax.plot(*zip(*frontier), color="#18202b", alpha=0.35, linewidth=2, label="Trained classifier, all thresholds")
    for s in out:
        marker = "s" if s["key"] in colors else "o"
        ax.scatter(s["cost_rel"], s["quality"], s=60, marker=marker,
                   color=colors.get(s["key"], "#18202b"), zorder=3, edgecolor="white", linewidth=1.5)
        if "quality_ci" in s:
            ax.plot([s["cost_rel"]] * 2, s["quality_ci"], color="#18202b", alpha=0.35, linewidth=2)
    ax.set_xlabel("Cost, as a share of always using Opus")
    ax.set_ylabel(f"Answers judged as good as Opus ({criterion})")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(-0.02, 1.08)
    ax.grid(axis="y", color="#d6dbd4")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if sweep:
        ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    place_labels(fig, ax, [(s["cost_rel"], s["quality"], s["name"]) for s in out])
    fig.savefig(RESULTS / "frontier.png")


if __name__ == "__main__":
    main()
