"""Step 3: turn probabilities into yes/no flags at thresholds that were fixed in advance.

The models give each person a probability. A threshold t turns it into a decision:
probability >= t means "flag". This file reads a predictions file made by run_comparison.py
(or local_llm.py / run_erisk.py) and prints sensitivity, specificity, PPV, NPV and F1 at each t.

    python thresholds.py --predictions results/dev_predictions.csv

Decisions 12 and 13 (14 Nov). The thresholds come from a cost ratio, not from any data:
if a miss is judged N times as costly as a false alarm, t = 1 / (1 + N)
(Pauker & Kassirer, 1980; Elkan, 2001; Vickers & Elkin, 2006).
Main threshold: N = 3, t = 0.25. Sensitivity checks: N = 4 (t = 0.20) and N = 2 (t = 0.33).
Nothing here is tuned on dev or test. These are secondary results; model selection uses the Brier skill score.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
MAIN_COST_RATIO = 3
COST_RATIOS = [3, 4, 2]     # a miss counts as N false alarms; the first one is the main analysis


def cost_ratio_threshold(n):
    return 1 / (1 + n)


def threshold_metrics(y, p, t):
    """Counts and rates at threshold t. Rates are NaN when their denominator is 0."""
    y, flag = np.asarray(y).astype(int), np.asarray(p) >= t
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    div = lambda a, b: a / b if b else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn), "f1": div(2 * tp, 2 * tp + fp + fn)}


def bootstrap_ci(y, p, t, n=2000):
    """95% intervals from resampling the scored people. The threshold stays fixed (it was set in advance)."""
    rng = np.random.default_rng(SEED)
    draws = pd.DataFrame([threshold_metrics(y[idx], p[idx], t)
                          for idx in (rng.integers(0, len(y), len(y)) for _ in range(n))])
    rates = ["sensitivity", "specificity", "ppv", "npv", "f1"]
    return ({f"{k}_lo": draws[k].quantile(0.025) for k in rates}
            | {f"{k}_hi": draws[k].quantile(0.975) for k in rates})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, help="a *_predictions.csv file")
    args = ap.parse_args()

    preds = pd.read_csv(args.predictions)
    y = preds["y"].values.astype(int)

    rows = []
    for n in COST_RATIOS:
        t = cost_ratio_threshold(n)
        print(f"\nMiss = {n} false alarms, threshold {t:.2f}" + ("  (main)" if n == MAIN_COST_RATIO else "  (sensitivity check)"))
        for config in [c for c in preds.columns if c not in ("participant_id", "y")]:
            p = preds[config].values
            rows.append({"config": config, "cost_ratio": n, "threshold": t, "main": n == MAIN_COST_RATIO,
                         **threshold_metrics(y, p, t), **bootstrap_ci(y, p, t)})
            r = rows[-1]
            print(f"  {config:32s} sens {r['sensitivity']:.2f}  spec {r['specificity']:.2f}  PPV {r['ppv']:.2f}"
                  f"  NPV {r['npv']:.2f}  F1 {r['f1']:.2f}  (TP {r['tp']} FP {r['fp']} FN {r['fn']} TN {r['tn']})")

    out = Path(args.predictions).with_name(Path(args.predictions).name.replace("_predictions", "_threshold_metrics"))
    pd.DataFrame(rows).round(4).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
