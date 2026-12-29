"""ML course version: figures and one paired comparison for DAIC-WOZ only (numbers only; reads results/).

    python make_ml_course.py                   (reads results/, writes results/ml_course/)

The ML course paper keeps two models on the DAIC-WOZ test set: the locked model and the zero-shot LLM with
reasoning off. No eRisk, no reasoning-on LLM. Nothing is refitted, rescored or sent to the LLM, and no lock is
touched: everything comes from files that earlier runs already saved.

Figures (PNG 300 dpi + PDF), in results/ml_course/:
  figA_imbalance          Brier skill score of the 12 configurations on dev and test, grouped by representation
                          and framing, one marker per imbalance setting (dev_results.csv, test_results.csv)
  figB_forest_test        Brier skill score and ROC-AUC with 95% intervals: locked model vs LLM reasoning off
  figC_calibration_test   predicted risk vs observed share, 5 equal-sized bins, both models
  figD_risk_by_label_test each person's predicted risk by true label, with the 0.20 / 0.25 / 0.33 thresholds

Paired comparison (same participants, 2,000 resamples, same seed and base rate as paired_comparison.py):
  test  LLM reasoning off minus locked model: BSS and ROC-AUC differences -> results/ml_course/paired_ml_course.csv

Missing files are skipped and named. The script prints file names and metric values only, never any text.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import make_figures as mf
import paired_comparison as pc

LOCKED = mf.LOCKED
REPS = [("embed", "Sentence embeddings"), ("tfidf", "TF-IDF")]
FRAMINGS = [("dimensional", "dimensional"), ("categorical", "categorical")]
IMBALANCE = [("none", "No correction", "o"), ("weights", "Class weights", "s"), ("smote", "SMOTE", "D")]
DATASETS = [("dev", "Development set (n = 35)", mf.GREY), ("test", "Test set (n = 47)", mf.BLUE)]


def course_series(res, model):
    """Test-set series for the two models kept in the course paper."""
    specs = [("Locked model", mf.BLUE, "-", ["test_predictions.csv"], model),
             ("LLM, reasoning off", mf.ORANGE, "--", ["llm_test_nothink_predictions.csv"], None)]
    items, missing = [], []
    for label, colour, ls, files, col in specs:
        path = next((res / f for f in files if (res / f).exists()), None)
        if path is None:
            missing.append(files[0])
            continue
        df = pd.read_csv(path, dtype={"participant_id": str})
        cols = [c for c in df.columns if c not in ("participant_id", "y")]
        col = col if col is not None else (cols[0] if len(cols) == 1 else None)
        if col is None or col not in df:
            raise SystemExit(f"{path.name}: cannot find the model column (use --model if the locked model differs).")
        items.append({"label": label, "colour": colour, "ls": ls, "file": path.name,
                      "ids": df["participant_id"].values, "y": df["y"].values.astype(int),
                      "p": df[col].values.astype(float)})
    if len(items) == 2:
        a, b = (pd.Series(s["y"], index=s["ids"]) for s in items)
        if set(a.index) != set(b.index) or not (a.sort_index() == b.sort_index()).all():
            raise SystemExit("The two test prediction files do not hold the same participants and labels.")
    return items, missing


def fig_imbalance(res, out):
    tables = {}
    for ds, *_ in DATASETS:
        path = res / f"{ds}_results.csv"
        if path.exists():
            tables[ds] = pd.read_csv(path).set_index("config")
        else:
            print(f"  figA: {path.name} not found (skipped)")
    if not tables:
        return
    groups = [(r, f) for r, _ in REPS for f, _ in FRAMINGS]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    ax.axhline(0, color=mf.GREY, lw=1, ls=":", zorder=1)
    for g, (rep, framing) in enumerate(groups):
        for d, (ds, _, colour) in enumerate(DATASETS):
            if ds not in tables:
                continue
            for i, (imb, _, marker) in enumerate(IMBALANCE):
                name = f"{rep}_{framing}_{imb}"
                if name not in tables[ds].index:
                    continue
                r = tables[ds].loc[name]
                x = g + (d - 0.5) * 0.42 + (i - 1) * 0.12
                ax.plot([x, x], [r["brier_skill_lo"], r["brier_skill_hi"]], color=colour, lw=1.2, alpha=0.6, zorder=2)
                locked = name == LOCKED
                ax.plot(x, r["brier_skill"], marker=marker, ms=6.5 if locked else 5, color=colour,
                        mfc=colour if locked else "white", mec=colour, mew=1.4, ls="none", zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{dict(REPS)[r]}\n{dict(FRAMINGS)[f]}" for r, f in groups])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Brier skill score (95% interval)")
    ax.set_title("Imbalance handling within each representation and framing", loc="left")
    handles = [Line2D([], [], ls="none", marker=m, mfc="white", mec=mf.INK2, ms=5, label=lab) for _, lab, m in IMBALANCE]
    handles += [Line2D([], [], color=c, lw=2, label=lab) for _, lab, c in DATASETS]
    handles += [Line2D([], [], ls="none", marker="D", mfc=mf.INK2, mec=mf.INK2, ms=6, label="Locked model (filled)")]
    ax.set_xlabel("0 = no better than giving everyone the training prevalence (0.28 dev, 0.30 test). "
                  "Within each group, left to right: no correction, class weights, SMOTE.", fontsize=7, color=mf.INK2)
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=7)
    mf.save(fig, out, "figA_imbalance")


def fig_forest(res, out, model):
    rows = []
    for label, colour, marker, files, config in [
            ("Locked model", mf.BLUE, "o", ["test_results.csv"], model),
            ("LLM, reasoning off", mf.ORANGE, "D", ["llm_test_nothink_results.csv"], None)]:
        r, name = mf.result_row(res, files, config)
        if r is None:
            print(f"  figB: {name} not found (skipped)")
        else:
            rows.append((label, colour, marker, r))
    if not rows:
        return
    ypos = [-i for i in range(len(rows))]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.9), sharey=True, constrained_layout=True)
    for ax, (key, title, ref, ref_label) in zip(axes, [
            ("brier_skill", "Brier skill score", 0, "0 = no better than the base rate"),
            ("roc_auc", "ROC-AUC", 0.5, "0.5 = chance")]):
        ax.axvline(ref, color=mf.GREY, lw=1, ls=":", zorder=1)
        for (label, colour, marker, r), yy in zip(rows, ypos):
            v, lo, hi = r[key], r[f"{key}_lo"], r[f"{key}_hi"]
            ax.plot([lo, hi], [yy, yy], color=colour, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(v, yy, marker=marker, ms=7, color=colour, mfc="white" if marker == "D" else colour, mec=colour,
                    mew=1.6, ls="none", zorder=3)
            ax.text(hi, yy, f"  {v:.2f}", fontsize=6.5, color=mf.INK2, ha="left", va="center")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.text(ref, ypos[-1] - 0.45, ref_label, fontsize=6.5, color=mf.GREY, ha="left", va="top")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([label for label, *_ in rows])
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylim(ypos[-1] - 0.9, 0.5)
    fig.text(0.01, -0.12, "DAIC-WOZ test set (n = 47, 14 with PHQ-8 ≥ 10). Brier skill score is against giving "
             "everyone the training prevalence (0.30). Lines: 95% bootstrap intervals.", fontsize=7, color=mf.INK2)
    mf.save(fig, out, "figB_forest_test")


def fig_calibration(items, out):
    fig, ax = plt.subplots(figsize=(3.9, 4.1), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color=mf.GREY, lw=1, ls=":", zorder=1)
    for s, dx in zip(items, np.linspace(-0.008, 0.008, len(items))):
        bins = pd.qcut(s["p"], mf.BINS["test"], duplicates="drop")
        g = pd.DataFrame({"p": s["p"], "y": s["y"], "b": bins}).groupby("b", observed=True)
        mean_p, obs, k, n = g["p"].mean().values, g["y"].mean().values, g["y"].sum().values, g["y"].size().values
        lo, hi = np.array([mf.wilson(a, b) for a, b in zip(k, n)]).T
        ax.errorbar(mean_p + dx, obs, yerr=[obs - lo, hi - obs], fmt="none", ecolor=s["colour"], elinewidth=0.9,
                    alpha=0.45, capsize=0, zorder=2)
        ax.plot(mean_p + dx, obs, color=s["colour"], ls=s["ls"], lw=2, marker="o", ms=5.5,
                mfc=s["colour"] if s["ls"] == "-" else "white", mec=s["colour"], mew=1.5, label=s["label"], zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted risk (bin mean)")
    ax.set_ylabel("Observed share with PHQ-8 ≥ 10")
    mf.panel_title(ax, "test", items)
    ax.legend(loc="upper left")
    fig.text(0.01, -0.06, f"Dotted line: perfect calibration. {mf.BINS['test']} bins of equal size.\n"
             "Bars: 95% Wilson interval. Above the line = risk underestimated.", fontsize=7, color=mf.INK2)
    mf.save(fig, out, "figC_calibration_test")


def fig_risk_by_label(items, out):
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(3.9, 3.9), constrained_layout=True)
    for t in mf.THRESHOLDS:
        ax.axhline(t, color=mf.GREY, lw=1.4 if t == 0.25 else 0.8, ls="-" if t == 0.25 else "--", zorder=1)
        ax.text(len(items) - 0.4, t, f" {t:.2f}" + (" (main)" if t == 0.25 else ""), color=mf.INK2, fontsize=6.5,
                va="center", ha="left", clip_on=False)
    for i, s in enumerate(items):
        for lab, dx in ((0, -0.2), (1, 0.2)):
            p = s["p"][s["y"] == lab]
            ax.scatter(i + dx + rng.uniform(-0.09, 0.09, len(p)), p, s=11, color=s["colour"] if lab else "white",
                       edgecolor=s["colour"], linewidth=0.8, alpha=0.85, zorder=3)
            if len(p):
                q1, med, q3 = np.percentile(p, [25, 50, 75])
                ax.plot([i + dx - 0.13, i + dx + 0.13], [med, med], color=mf.INK, lw=2, zorder=4,
                        solid_capstyle="round")
                ax.plot([i + dx, i + dx], [q1, q3], color=mf.INK, lw=1, zorder=4)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([mf.SHORT[s["label"]] for s in items], fontsize=7.5)
    ax.set_xlim(-0.6, len(items) - 0.4)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Predicted risk")
    mf.panel_title(ax, "test", items)
    handles = [Line2D([], [], ls="none", marker="o", mfc="white", mec=mf.INK2, ms=5, label="PHQ-8 < 10 (left)"),
               Line2D([], [], ls="none", marker="o", mfc=mf.INK2, mec=mf.INK2, ms=5, label="PHQ-8 ≥ 10 (right)"),
               Line2D([], [], color=mf.INK, lw=2, label="Median and middle half")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=7)
    mf.save(fig, out, "figD_risk_by_label_test")


def paired_test(items, res, out, prevalence):
    if len(items) < 2:
        print("Paired comparison skipped: needs both test prediction files.")
        return
    locked, llm = (pd.Series(s["p"], index=s["ids"]) for s in items)
    y = pd.Series(items[0]["y"], index=items[0]["ids"])
    ids = y.index
    prev = pc.prevalence(res, "test", prevalence)
    r = pc.paired(y[ids].values, locked[ids].values, llm[ids].values, prev)
    print(f"test  LLM reasoning off minus locked (n={len(ids)}):  "
          f"BSS {r['bss_diff']:+.3f} ({r['bss_diff_lo']:+.3f} to {r['bss_diff_hi']:+.3f})   "
          f"ROC-AUC {r['auc_diff']:+.3f} ({r['auc_diff_lo']:+.3f} to {r['auc_diff_hi']:+.3f})")
    row = {"set": "test", "a": "locked", "b": "llm_reasoning_off", "n": len(ids), "positives": int(y.sum()),
           "base_rate": round(prev, 4), "file_a": items[0]["file"], "file_b": items[1]["file"], **r}
    pd.DataFrame([row]).round(4).to_csv(out / "paired_ml_course.csv", index=False)
    print(f"Saved {out / 'paired_ml_course.csv'}. Positive = the LLM scores higher; an interval that includes 0 "
          f"means no difference shown.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--model", default=LOCKED, help="the locked model's config name")
    ap.add_argument("--prevalence", type=float, help="base rate for the BSS (default: read from the test run record)")
    args = ap.parse_args()
    res = Path(args.results)
    out = res / "ml_course"
    out.mkdir(parents=True, exist_ok=True)

    items, missing = course_series(res, args.model)
    print("test: " + (", ".join(s["file"] for s in items) or "no prediction files"))
    if missing:
        print("Not found (skipped): " + ", ".join(missing))
    fig_imbalance(res, out)
    fig_forest(res, out, args.model)
    if items:
        fig_calibration(items, out)
        fig_risk_by_label(items, out)
    paired_test(items, res, out, args.prevalence)
    print(f"\nEverything in {out}")


if __name__ == "__main__":
    main()
