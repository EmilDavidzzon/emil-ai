"""Step 4: train the routing classifier and pick its thresholds.

Needs data/features.jsonl (from `npm run features -- eval/data/prompts.jsonl > eval/data/features.jsonl`)
and data/labels.jsonl (from judge.py).

Two logistic regressions on standardized features:
  up   : P(Haiku's answer is NOT as good as Opus's)
  opus : P(only Opus is good enough)
Routing: Opus if p_opus >= t_opus, else Sonnet if p_up >= t_up, else Haiku.

Thresholds are chosen on out-of-fold predictions (5-fold CV), so the numbers on the
results page are never measured on prompts the model was trained on. The final
weights are refit on all data and written to lib/router/weights.json.

    python train_router.py --target-quality 0.9
"""

import argparse
import json
from datetime import date

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

from common import DATA, REPO, read_jsonl, write_jsonl

WEIGHTS_PATH = REPO / "lib" / "router" / "weights.json"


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
    return ids, names, X, min_tier, ok, cost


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
        return 1 / (1 + np.exp(-(Xs @ self.coef_ + self.intercept_)))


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-quality", type=float, default=0.9,
                    help="Pick the cheapest thresholds whose CV quality is at least this.")
    ap.add_argument("--C", type=float, default=1.0, help="Inverse L2 regularization strength.")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    ids, names, X, min_tier, ok, cost = load()
    n = len(ids)
    print(f"{n} prompts. Cheapest sufficient model counts: {np.bincount(min_tier, minlength=3).tolist()}")
    if n < 150:
        print("Warning: under ~150 labelled prompts the thresholds will be noisy. Add more prompts to data/prompts.jsonl.")

    y_up = (min_tier >= 1).astype(int)
    y_opus = (min_tier == 2).astype(int)

    # Out-of-fold probabilities.
    can_stratify = np.bincount(min_tier, minlength=3).min() >= args.folds
    splitter = (StratifiedKFold(args.folds, shuffle=True, random_state=0) if can_stratify
                else KFold(args.folds, shuffle=True, random_state=0))
    p_up = np.zeros(n)
    p_opus = np.zeros(n)
    for tr, te in splitter.split(X, min_tier):
        Xs_tr, mu, sd = standardize(X[tr], X[tr])
        Xs_te = (X[te] - mu) / sd
        p_up[te] = Head(args.C).fit(Xs_tr, y_up[tr]).predict(Xs_te)
        p_opus[te] = Head(args.C).fit(Xs_tr, y_opus[tr]).predict(Xs_te)

    # Threshold sweep on out-of-fold predictions.
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    sweep = []
    for t_up in grid:
        for t_opus in grid:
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

    # Refit on all data for serving.
    Xs, mu, sd = standardize(X, X)
    up = Head(args.C).fit(Xs, y_up)
    op = Head(args.C).fit(Xs, y_opus)
    weights = {
        "version": f"trained-{date.today().isoformat()}-n{n}",
        "trained": True,
        "note": f"Fit by eval/train_router.py on {n} judged prompts. Thresholds chosen on {args.folds}-fold CV "
                f"for quality >= {args.target_quality}.",
        "features": names,
        "mean": mu.round(6).tolist(),
        "std": sd.round(6).tolist(),
        "up": {"bias": round(up.intercept_, 6), "weights": np.round(up.coef_, 6).tolist()},
        "opus": {"bias": round(op.intercept_, 6), "weights": np.round(op.coef_, 6).tolist()},
        "thresholds": {"up": best["t_up"], "opus": best["t_opus"]},
    }
    WEIGHTS_PATH.write_text(json.dumps(weights, indent=2) + "\n")
    print(f"Wrote {WEIGHTS_PATH.relative_to(REPO)}")

    write_jsonl(DATA / "cv_predictions.jsonl",
                [{"id": i, "p_up": float(a), "p_opus": float(b)} for i, a, b in zip(ids, p_up, p_opus)])
    write_jsonl(DATA / "threshold_sweep.jsonl", sweep)

    print("\nLargest standardized coefficients (up head):")
    for name, w in sorted(zip(names, up.coef_), key=lambda t: -abs(t[1]))[:6]:
        print(f"  {name:20s} {w:+.2f}")


if __name__ == "__main__":
    main()
