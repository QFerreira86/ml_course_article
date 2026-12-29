"""Step 6: one readable table from the results files (numbers only, safe to share).

    python make_tables.py                      (reads results/, writes results/tables.md)

Each metric is shown with its 95% bootstrap interval. Configurations are sorted by the
Brier skill score, the metric that selects the model on dev.
"""
import argparse
from pathlib import Path

import pandas as pd

METRICS = [("brier_skill", "BSS"), ("brier", "Brier"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"),
           ("cal_intercept", "Cal. intercept"), ("cal_slope", "Cal. slope")]
RATES = [("sensitivity", "Sens."), ("specificity", "Spec."), ("ppv", "PPV")]


def cell(row, key):
    if pd.isna(row.get(key)):
        return "n/a"
    lo, hi = row.get(f"{key}_lo"), row.get(f"{key}_hi")
    return f"{row[key]:.2f}" if pd.isna(lo) else f"{row[key]:.2f} ({lo:.2f} to {hi:.2f})"


def table(df, columns, first):
    lines = ["| " + " | ".join(first + [label for _, label in columns]) + " |",
             "|" + "---|" * (len(first) + len(columns))]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join([str(r[c]) for c in first_keys(first)] + [cell(r, k) for k, _ in columns]) + " |")
    return "\n".join(lines)


def first_keys(first):
    return {"Configuration": ["config"], "Threshold": ["threshold"]}.get(first[0], ["config"]) if len(first) == 1 \
        else ["threshold", "config"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    folder, parts = Path(args.results), []
    for path in sorted(folder.glob("*_results.csv")):
        df = pd.read_csv(path).sort_values("brier_skill", ascending=False)
        parts.append(f"## {path.stem}\n\n" + table(df, METRICS, ["Configuration"]))
    for path in sorted(folder.glob("*_threshold_metrics.csv")):
        df = pd.read_csv(path).sort_values(["threshold", "config"])
        df["threshold"] = df["threshold"].map("{:.2f}".format)
        parts.append(f"## {path.stem}\n\n" + table(df, RATES, ["Threshold", "Configuration"]))
    if not parts:
        raise SystemExit(f"No results files in {folder}.")
    out = folder / "tables.md"
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print("\n\n".join(parts))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
