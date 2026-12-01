"""Check the judge against your own labels.

Open data/answers.jsonl next to data/human_sample.csv, read each cheap answer and
Opus's answer for the listed prompt, and put 1 in your_ok if the cheap answer is at
least as good, else 0. Then run this. Reports raw agreement and Cohen's kappa.
"""

import csv

from common import DATA


def main() -> None:
    rows = [r for r in csv.DictReader((DATA / "human_sample.csv").open()) if r["your_ok"].strip() in ("0", "1")]
    if not rows:
        raise SystemExit("Fill in the your_ok column of data/human_sample.csv first.")
    j = [int(r["judge_ok"]) for r in rows]
    h = [int(r["your_ok"]) for r in rows]
    n = len(rows)
    po = sum(a == b for a, b in zip(j, h)) / n
    pj, ph = sum(j) / n, sum(h) / n
    pe = pj * ph + (1 - pj) * (1 - ph)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    judge_harsher = sum(1 for a, b in zip(j, h) if a == 0 and b == 1)
    judge_softer = sum(1 for a, b in zip(j, h) if a == 1 and b == 0)
    print(f"{n} items. Agreement {po:.0%}, Cohen's kappa {kappa:.2f}")
    print(f"Judge stricter than you on {judge_harsher}, more lenient on {judge_softer}")


if __name__ == "__main__":
    main()
