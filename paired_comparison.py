"""Paired bootstrap: is one model better than another on the SAME people? (decision 32; 20 Nov)

Uses only the saved predictions: nothing is refitted, rescored or sent to the LLM, and no lock is touched.
Each of 2,000 resamples draws the same participants for both models (that is what makes it paired), then
takes the difference B minus A in:
  BSS      (against the same base rate as the main tables, so it equals the Brier difference / base Brier)
  ROC-AUC
A difference interval that includes 0 means the data cannot say which model is better.

Comparisons (A vs B):
  main       test   locked model vs LLM (main row)
             eRisk  locked model vs LLM (main row)
  secondary  test   LLM (main) vs LLM reasoning off
             eRisk  LLM (main) vs LLM reasoning off
Missing files are skipped and named.

    python paired_comparison.py               (reads results/, writes results/paired_comparison.csv)

The output is not named *_results.csv on purpose, so make_tables.py does not pick it up. Numbers only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from run_comparison import SEED

LOCKED = "embed_dimensional_smote"
N_BOOT = 2000
LLM_MAIN = {"test": ["llm_test_sensitivity_predictions.csv", "llm_test_predictions.csv"],
            "erisk": ["llm_erisk_sensitivity_predictions.csv", "llm_erisk_predictions.csv"]}
LOCKED_FILE = {"test": "test_predictions.csv", "erisk": "erisk_transfer_predictions.csv"}
NOTHINK = {"test": "llm_test_nothink_predictions.csv", "erisk": "llm_erisk_nothink_predictions.csv"}
RECORD = {"test": "test_run_record.json", "erisk": "erisk_transfer_run_record.json"}


def load(res, files, column=None):
    """(file name, Series of predictions indexed by participant, Series of labels) or None if missing."""
    path = next((res / f for f in files if (res / f).exists()), None)
    if path is None:
        return None
    df = pd.read_csv(path, dtype={"participant_id": str}).set_index("participant_id")
    cols = [c for c in df.columns if c != "y"]
    col = column if column is not None else (cols[0] if len(cols) == 1 else None)
    if col is None or col not in df:
        raise SystemExit(f"{path.name}: cannot find the model column.")
    return path.name, df[col].astype(float), df["y"].astype(int)


def prevalence(res, ds, given):
    if given is not None:
        return given
    path = res / RECORD[ds]
    if not path.exists():
        raise SystemExit(f"No {path.name} to read the base rate from. Pass --prevalence (0.2958 = 42/142).")
    return float(json.loads(path.read_text(encoding="utf-8"))["prevalence_fit"])


def scores(y, p, base_brier):
    return 1 - brier_score_loss(y, p) / base_brier, roc_auc_score(y, p)


def paired(y, pa, pb, prev):
    rng = np.random.default_rng(SEED)
    base = lambda yy: brier_score_loss(yy, np.full(len(yy), prev))  # noqa: E731
    bss_a, auc_a = scores(y, pa, base(y))
    bss_b, auc_b = scores(y, pb, base(y))
    d_bss, d_auc = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        b = base(y[idx])
        sa, aa = scores(y[idx], pa[idx], b)
        sb, ab = scores(y[idx], pb[idx], b)
        d_bss.append(sb - sa)
        d_auc.append(ab - aa)
    d_bss, d_auc = np.array(d_bss), np.array(d_auc)
    return {"bss_a": bss_a, "bss_b": bss_b, "bss_diff": bss_b - bss_a,
            "bss_diff_lo": np.quantile(d_bss, 0.025), "bss_diff_hi": np.quantile(d_bss, 0.975),
            "bss_share_b_not_better": float((d_bss <= 0).mean()),
            "auc_a": auc_a, "auc_b": auc_b, "auc_diff": auc_b - auc_a,
            "auc_diff_lo": np.quantile(d_auc, 0.025), "auc_diff_hi": np.quantile(d_auc, 0.975),
            "auc_share_b_not_better": float((d_auc <= 0).mean()), "resamples": len(d_bss)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--model", default=LOCKED, help="the locked model's config name")
    ap.add_argument("--prevalence", type=float, help="base rate for the BSS (default: read from the run records)")
    args = ap.parse_args()
    res = Path(args.results)

    rows, skipped = [], []
    for ds in ("test", "erisk"):
        locked = load(res, [LOCKED_FILE[ds]], args.model)
        llm = load(res, LLM_MAIN[ds])
        nothink = load(res, [NOTHINK[ds]])
        for kind, a_name, a, b_name, b in (("main", "locked", locked, "llm_main", llm),
                                           ("secondary", "llm_main", llm, "llm_reasoning_off", nothink)):
            if a is None or b is None:
                skipped.append(f"{ds} {a_name} vs {b_name}")
                continue
            ids = a[1].index.intersection(b[1].index)
            if len(ids) != len(a[1]) or len(ids) != len(b[1]) or not (a[2][ids] == b[2][ids]).all():
                raise SystemExit(f"{ds}: {a[0]} and {b[0]} do not hold the same participants and labels.")
            y = a[2][ids].values
            prev = prevalence(res, ds, args.prevalence)
            r = paired(y, a[1][ids].values, b[1][ids].values, prev)
            rows.append({"set": ds, "kind": kind, "a": a_name, "b": b_name, "n": len(y), "positives": int(y.sum()),
                         "base_rate": round(prev, 4), "file_a": a[0], "file_b": b[0], **r})
            print(f"{ds:5s} {kind:9s} {b_name} minus {a_name} (n={len(y)}):  "
                  f"BSS {r['bss_diff']:+.3f} ({r['bss_diff_lo']:+.3f} to {r['bss_diff_hi']:+.3f})   "
                  f"ROC-AUC {r['auc_diff']:+.3f} ({r['auc_diff_lo']:+.3f} to {r['auc_diff_hi']:+.3f})")
    if skipped:
        print("Skipped (files missing): " + "; ".join(skipped))
    if not rows:
        raise SystemExit("Nothing to compare.")
    pd.DataFrame(rows).round(4).to_csv(res / "paired_comparison.csv", index=False)
    print(f"\nPositive = the second model (b) scores higher. An interval that includes 0: no difference shown.\n"
          f"Saved {res / 'paired_comparison.csv'}. Nothing refitted; locks unchanged.")


if __name__ == "__main__":
    main()
