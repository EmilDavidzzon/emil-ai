"""Step 4: train the routing classifier and pick its thresholds.

Needs data/features.jsonl (from `npm run features -- eval/data/prompts.jsonl > eval/data/features.jsonl`)
and data/labels.jsonl (from judge.py).

Two logistic regressions on standardized features:
  up   : P(Haiku's answer is NOT as good as Opus's)
  opus : P(only Opus is good enough)
Routing: Opus if p_opus >= t_opus, else Sonnet if p_up >= t_up, else Haiku.

The L2 strength C is picked from a small grid by cross-validated log loss (both
heads summed). Thresholds are then chosen on out-of-fold predictions (5-fold CV),
so the numbers on the results page are never measured on prompts the model was
trained on.

By default lib/router/weights.json is only overwritten when the cross-validated
classifier beats always-Sonnet: lower cost at equal or better quality. Otherwise
the weights the site runs on are left as they are. --force-write writes them
anyway, for when you've decided the comparison that matters is against the
weights the site runs now. Either way the run is recorded in
data/train_summary.json, which analyze.py reads.

    python train_router.py --target-quality 0.9
    python train_router.py --target-quality 0.9 --C 0.3        # skip the C search
    python train_router.py --target-quality 0.9 --force-write  # write weights.json regardless
"""

import argparse
import json
from datetime import date

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

from common import DATA, REPO, read_jsonl, write_jsonl

WEIGHTS_PATH = REPO / "lib" / "router" / "weights.json"
TRAIN_SUMMARY_PATH = DATA / "train_summary.json"
C_GRID = [0.03, 0.1, 0.3, 1.0]


def load():
    feats = {r["id"]: r for r in read_jsonl(DATA / "features.jsonl")}
    labels = {r["id"]: r for r in read_jsonl(DATA / "labels.jsonl")}
    answers = {}
    for a in read_jsonl(DATA / "answers.jsonl"):
        answers.setdefault(a["id"], {})[a["tier"]] = a["cost_usd"]
    ids = [i for i in labels if i in feats and len(answers.get(i, {})) == 3]
    if not ids:
        raise SystemExit("No prompts with features, labels and all three answers. Run the earlier steps first.")
    names = feats[ids[0]]["feature_names"]
    X = np.array([feats[i]["vector"] for i in ids], dtype=float)
    min_tier = np.array([labels[i]["min_tier"] for i in ids])
    ok = np.array([[labels[i]["ok"][str(t)] for t in (0, 1, 2)] for i in ids], dtype=float)
    cost = np.array([[answers[i][t] for t in (0, 1, 2)] for i in ids])
    criterion = labels[ids[0]].get("criterion", "strict")
    return ids, names, X, min_tier, ok, cost, criterion


class Head:
    """Logistic regression that degrades gracefully when a class is missing."""

    def __init__(self, C: float):
        self.C = C

    def fit(self, Xs: np.ndarray, y: np.ndarray):
        if y.min() == y.max():
            rate = (y.sum() + 0.5) / (len(y) + 1)  # smoothed constant
            self.coef_, self.intercept_ = np.zeros(Xs.shape[1]), float(np.log(rate / (1 - rate)))
        else:
            m = LogisticRegression(C=self.C, max_iter=2000).fit(Xs, y)
            self.coef_, self.intercept_ = m.coef_[0], float(m.intercept_[0])
        return self

    def predict(self, Xs: np.ndarray) -> np.ndarray:
        # Clipped so held-out rows far outside the training range don't overflow exp();
        # the probabilities are unchanged (they saturate at 0 or 1 either way).
        z = np.clip(Xs @ self.coef_ + self.intercept_, -500, 500)
        return 1 / (1 + np.exp(-z))


def standardize(X_train: np.ndarray, X: np.ndarray):
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def route(p_up: np.ndarray, p_opus: np.ndarray, t_up: float, t_opus: float) -> np.ndarray:
    return np.where(p_opus >= t_opus, 2, np.where(p_up >= t_up, 1, 0))


def evaluate(choice: np.ndarray, ok: np.ndarray, cost: np.ndarray) -> tuple[float, float]:
    idx = np.arange(len(choice))
    quality = ok[idx, choice].mean()
    cost_rel = cost[idx, choice].sum() / cost[:, 2].sum()
    return float(quality), float(cost_rel)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def out_of_fold(X, y_up, y_opus, splits, C):
    p_up = np.zeros(len(X))
    p_opus = np.zeros(len(X))
    for tr, te in splits:
        Xs_tr, mu, sd = standardize(X[tr], X[tr])
        Xs_te = (X[te] - mu) / sd
        p_up[te] = Head(C).fit(Xs_tr, y_up[tr]).predict(Xs_te)
        p_opus[te] = Head(C).fit(Xs_tr, y_opus[tr]).predict(Xs_te)
    return p_up, p_opus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-quality", type=float, default=0.9,
                    help="Pick the cheapest thresholds whose CV quality is at least this.")
    ap.add_argument("--C", type=float, default=None,
                    help=f"Inverse L2 regularization strength. Default: picked from {C_GRID} by CV log loss.")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--force-write", action="store_true",
                    help="Write lib/router/weights.json even if the classifier doesn't beat always-Sonnet.")
    args = ap.parse_args()

    ids, names, X, min_tier, ok, cost, criterion = load()
    n = len(ids)
    print(f"{n} prompts ({criterion} labels). Cheapest sufficient model counts: {np.bincount(min_tier, minlength=3).tolist()}")
    if n < 150:
        print("Warning: under ~150 labelled prompts the thresholds will be noisy. Add more prompts to data/prompts.jsonl.")

    y_up = (min_tier >= 1).astype(int)
    y_opus = (min_tier == 2).astype(int)

    # Same folds for every C, so the comparison is like for like.
    can_stratify = np.bincount(min_tier, minlength=3).min() >= args.folds
    splitter = (StratifiedKFold(args.folds, shuffle=True, random_state=0) if can_stratify
                else KFold(args.folds, shuffle=True, random_state=0))
    splits = list(splitter.split(X, min_tier))

    grid = [args.C] if args.C is not None else C_GRID
    c_losses = {}
    print("\nCross-validated log loss by C:")
    print(f"  {'C':>5s} {'up head':>8s} {'opus head':>10s} {'total':>7s}")
    for C in grid:
        pu, po = out_of_fold(X, y_up, y_opus, splits, C)
        lu, lo = log_loss(y_up, pu), log_loss(y_opus, po)
        c_losses[C] = {"up": round(lu, 4), "opus": round(lo, 4), "total": round(lu + lo, 4)}
        print(f"  {C:>5g} {lu:>8.3f} {lo:>10.3f} {lu + lo:>7.3f}")
    best_C = min(grid, key=lambda C: c_losses[C]["total"])
    print(f"Chosen C = {best_C:g}")
    p_up, p_opus = out_of_fold(X, y_up, y_opus, splits, best_C)

    # Threshold sweep on out-of-fold predictions.
    t_grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    sweep = []
    for t_up in t_grid:
        for t_opus in t_grid:
            q, c = evaluate(route(p_up, p_opus, t_up, t_opus), ok, cost)
            sweep.append({"t_up": float(t_up), "t_opus": float(t_opus), "quality": q, "cost_rel": c})
    feasible = [s for s in sweep if s["quality"] >= args.target_quality]
    if feasible:
        best = min(feasible, key=lambda s: (s["cost_rel"], -s["quality"]))
    else:
        best = max(sweep, key=lambda s: (s["quality"], -s["cost_rel"]))
        print(f"No thresholds reach quality {args.target_quality}; using the highest-quality point instead.")
    print(f"Chosen thresholds: up={best['t_up']}, opus={best['t_opus']} -> "
          f"CV quality {best['quality']:.1%}, cost {best['cost_rel']:.1%} of always-Opus")

    # Does it beat always-Sonnet? Lower cost at equal or better quality.
    sonnet_q, sonnet_c = evaluate(np.ones(n, dtype=int), ok, cost)
    beats_sonnet = best["cost_rel"] < sonnet_c and best["quality"] >= sonnet_q
    print(f"Always-Sonnet on the same prompts: quality {sonnet_q:.1%}, cost {sonnet_c:.1%} of always-Opus")

    # Refit on all data with the chosen C.
    Xs, mu, sd = standardize(X, X)
    up = Head(best_C).fit(Xs, y_up)
    op = Head(best_C).fit(Xs, y_opus)
    version = f"trained-{date.today().isoformat()}-n{n}"
    write = beats_sonnet or args.force_write
    if write:
        weights = {
            "version": version,
            "trained": True,
            "note": f"Fit by eval/train_router.py on {n} prompts judged with the {criterion} criterion, C={best_C:g}. "
                    f"Thresholds chosen on {args.folds}-fold CV for quality >= {args.target_quality}.",
            "features": names,
            "mean": mu.round(6).tolist(),
            "std": sd.round(6).tolist(),
            "up": {"bias": round(up.intercept_, 6), "weights": np.round(up.coef_, 6).tolist()},
            "opus": {"bias": round(op.intercept_, 6), "weights": np.round(op.coef_, 6).tolist()},
            "thresholds": {"up": best["t_up"], "opus": best["t_opus"]},
        }
        WEIGHTS_PATH.write_text(json.dumps(weights, indent=2) + "\n")
        reason = "Beats always-Sonnet" if beats_sonnet else "Doesn't beat always-Sonnet, but --force-write"
        print(f"{reason}: wrote {WEIGHTS_PATH.relative_to(REPO)} ({version})")
    else:
        current = json.loads(WEIGHTS_PATH.read_text()).get("version")
        print(f"Doesn't beat always-Sonnet: left {WEIGHTS_PATH.relative_to(REPO)} unchanged ({current})")

    TRAIN_SUMMARY_PATH.write_text(json.dumps({
        "trained_at": date.today().isoformat(),
        "n_prompts": n,
        "criterion": criterion,
        "target_quality": args.target_quality,
        "folds": args.folds,
        "C": best_C,
        "cv_log_loss_by_C": {f"{C:g}": v for C, v in c_losses.items()},
        "thresholds": {"up": best["t_up"], "opus": best["t_opus"]},
        "cv_quality": round(best["quality"], 4),
        "cv_cost_rel": round(best["cost_rel"], 4),
        "always_sonnet": {"quality": round(sonnet_q, 4), "cost_rel": round(sonnet_c, 4)},
        "beats_always_sonnet": beats_sonnet,
        "weights_written": write,
        "forced": bool(args.force_write and not beats_sonnet),
        "version": version if write else None,
    }, indent=2) + "\n")

    write_jsonl(DATA / "cv_predictions.jsonl",
                [{"id": i, "p_up": float(a), "p_opus": float(b)} for i, a, b in zip(ids, p_up, p_opus)])
    write_jsonl(DATA / "threshold_sweep.jsonl", sweep)

    for label, head in (("up", up), ("opus", op)):
        print(f"\nLargest standardized coefficients ({label} head, C={best_C:g}, refit on all {n} prompts):")
        for name, w in sorted(zip(names, head.coef_), key=lambda t: -abs(t[1]))[:6]:
            print(f"  {name:20s} {w:+.2f}")


if __name__ == "__main__":
    main()
