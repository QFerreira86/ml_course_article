"""Step 7: the figures for the Results section (numbers only; runs on this PC, reads results/).

    python make_figures.py                     (reads results/, writes results/figures/)

Five figures, each saved as PNG (300 dpi, for Word and slides) and PDF (vector, for the journal):

  fig1_calibration      predicted risk vs what actually happened, in bins (test | eRisk)
  fig2_roc              ROC curves (test | eRisk)
  fig3_precision_recall precision-recall curves, with the prevalence line (test | eRisk)
  fig4_risk_by_label    each person's predicted risk, split by true label, with the thresholds 0.20 / 0.25 / 0.33
  fig5_forest           Brier skill score and ROC-AUC with 95% bootstrap intervals, all rows in one picture

Which files it uses (anything missing is skipped and named):
  test   locked model   test_predictions.csv / test_results.csv (column --model)
         LLM            llm_test_sensitivity_* (the merged final row, decision 30), else llm_test_*
         LLM, no-think  llm_test_nothink_*
  eRisk  locked model   erisk_transfer_*
         recalibrated   erisk_recalibration_* (intercept only; secondary analysis)
         LLM            llm_erisk_sensitivity_*, else llm_erisk_*
         LLM, no-think  llm_erisk_nothink_*

Recalibration only shifts every eRisk score by the same amount on the log-odds scale, so it keeps the ranking:
its ROC and precision-recall curves sit exactly on top of the locked model's (that is expected, not a bug).

Colours follow the model, never the order: locked = blue, LLM = orange (dashed when reasoning is off),
recalibrated = aqua, baselines = grey. The script prints file names only, never any numbers or text.
Needs matplotlib: pip install matplotlib
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

LOCKED = "embed_dimensional_smote"
THRESHOLDS = [0.20, 0.25, 0.33]       # from the cost ratio; 0.25 is the main one
BINS = {"test": 5, "erisk": 8}        # quantile bins for calibration (47 and 170 people)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # categorical slots 1-3 (validated all-pairs)
GREY, INK, INK2, GRID = "#8c8b86", "#0b0b0b", "#52514e", "#e6e5e1"
TITLES = {"test": ("DAIC-WOZ test set", "n = {n}, {pos} with PHQ-8 ≥ 10"),
          "erisk": ("eRisk transfer", "n = {n}, {pos} with BDI-II ≥ 19")}
SHORT = {"Locked model": "Locked", "Locked model (one-shot)": "Locked\n(one-shot)",
         "Locked model, recalibrated (secondary)": "Recalibrated\n(secondary)", "LLM (Gemma 4 12B)": "LLM",
         "LLM, reasoning off": "LLM,\nreasoning off"}
CUTOFF = {"test": "PHQ-8", "erisk": "BDI-II"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.labelsize": 9, "axes.labelcolor": INK, "axes.edgecolor": INK2, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "text.color": INK, "pdf.fonttype": 42,
})


def series_specs(model):
    """(dataset, label, colour, linestyle, prediction files to try in order, column or None = the only model column)."""
    return [
        ("test", "Locked model", BLUE, "-", ["test_predictions.csv"], model),
        ("test", "LLM (Gemma 4 12B)", ORANGE, "-",
         ["llm_test_sensitivity_predictions.csv", "llm_test_predictions.csv"], None),
        ("test", "LLM, reasoning off", ORANGE, "--", ["llm_test_nothink_predictions.csv"], None),
        ("erisk", "Locked model (one-shot)", BLUE, "-", ["erisk_transfer_predictions.csv"], model),
        ("erisk", "Locked model, recalibrated (secondary)", AQUA, "-",
         ["erisk_recalibration_predictions.csv"], f"{model}_recal_intercept"),
        ("erisk", "LLM (Gemma 4 12B)", ORANGE, "-",
         ["llm_erisk_sensitivity_predictions.csv", "llm_erisk_predictions.csv"], None),
        ("erisk", "LLM, reasoning off", ORANGE, "--", ["llm_erisk_nothink_predictions.csv"], None),
    ]


def load_series(res, model):
    """Returns {dataset: [dict(label, colour, ls, y, p, file)]}, skipping what is missing."""
    found, missing = {"test": [], "erisk": []}, []
    for ds, label, colour, ls, files, col in series_specs(model):
        path = next((res / f for f in files if (res / f).exists()), None)
        if path is None:
            missing.append(files[0])
            continue
        df = pd.read_csv(path, dtype={"participant_id": str})
        cols = [c for c in df.columns if c not in ("participant_id", "y")]
        col = col if col is not None else (cols[0] if len(cols) == 1 else None)
        if col is None or col not in df:
            raise SystemExit(f"{path.name}: cannot find the model column (use --model if the locked model differs).")
        found[ds].append({"label": label, "colour": colour, "ls": ls, "file": path.name,
                          "y": df["y"].values.astype(int), "p": df[col].values.astype(float)})
    for ds, items in found.items():
        ys = [s["y"] for s in items]
        if any(len(y) != len(ys[0]) or y.sum() != ys[0].sum() for y in ys[1:]):
            raise SystemExit(f"The {ds} prediction files do not hold the same participants. Check results/.")
    return found, missing


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def two_panels(height=3.6):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, height), constrained_layout=True)
    return fig, axes


def panel_title(ax, ds, items):
    y = items[0]["y"]
    head, sub = TITLES[ds]
    ax.set_title(head, loc="left", pad=16)
    ax.text(0, 1.015, sub.format(n=len(y), pos=int(y.sum())), transform=ax.transAxes, fontsize=7.5, color=INK2,
            va="bottom")


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  saved {name}.png and {name}.pdf")


def fig_calibration(series, out):
    fig, axes = two_panels(3.9)
    for ax, ds in zip(axes, ("test", "erisk")):
        items = series[ds]
        ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=":", zorder=1)
        if not items:
            ax.set_axis_off()
            continue
        offsets = np.linspace(-0.008, 0.008, len(items))
        for s, dx in zip(items, offsets):
            bins = pd.qcut(s["p"], BINS[ds], duplicates="drop")
            g = pd.DataFrame({"p": s["p"], "y": s["y"], "b": bins}).groupby("b", observed=True)
            mean_p, obs, k, n = g["p"].mean().values, g["y"].mean().values, g["y"].sum().values, g["y"].size().values
            lo, hi = np.array([wilson(a, b) for a, b in zip(k, n)]).T
            ax.errorbar(mean_p + dx, obs, yerr=[obs - lo, hi - obs], fmt="none", ecolor=s["colour"], elinewidth=0.9,
                        alpha=0.45, capsize=0, zorder=2)
            ax.plot(mean_p + dx, obs, color=s["colour"], ls=s["ls"], lw=2, marker="o", ms=5.5,
                    mfc=s["colour"] if s["ls"] == "-" else "white", mec=s["colour"], mew=1.5, label=s["label"],
                    zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Predicted risk (bin mean)")
        ax.set_ylabel("Observed share with the condition")
        panel_title(ax, ds, items)
    handles, seen = [], set()
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            lab = SHORT[lab].replace("\n", " ").replace(" (one-shot)", "")
            if lab not in seen:
                seen.add(lab)
                h.set_label(lab)
                handles.append(h)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=7.5)
    fig.text(0.01, -0.08, "Dotted line: perfect calibration. " f"Bins hold equal numbers of people ({BINS['test']} bins test, {BINS['erisk']} eRisk). "
             "Bars: 95% Wilson interval. Above the line = risk underestimated; below = overestimated.",
             fontsize=7, color=INK2)
    save(fig, out, "fig1_calibration")


def fig_roc(series, out):
    fig, axes = two_panels()
    for ax, ds in zip(axes, ("test", "erisk")):
        items = series[ds]
        ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=":", label="Chance (AUC 0.50)", zorder=1)
        if not items:
            ax.set_axis_off()
            continue
        for s in items:
            fpr, tpr, _ = roc_curve(s["y"], s["p"])
            ax.plot(fpr, tpr, color=s["colour"], ls=s["ls"], lw=2,
                    label=f"{s['label']} (AUC {roc_auc_score(s['y'], s['p']):.2f})", zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_aspect("equal")
        ax.set_xlabel("False positive rate (1 − specificity)")
        ax.set_ylabel("True positive rate (sensitivity)")
        panel_title(ax, ds, items)
        ax.legend(loc="lower right")
    save(fig, out, "fig2_roc")


def fig_pr(series, out):
    fig, axes = two_panels()
    for ax, ds in zip(axes, ("test", "erisk")):
        items = series[ds]
        if not items:
            ax.set_axis_off()
            continue
        prev = items[0]["y"].mean()
        ax.axhline(prev, color=GREY, lw=1, ls=":", label=f"Prevalence = no skill ({prev:.2f})", zorder=1)
        for s in items:
            prec, rec, _ = precision_recall_curve(s["y"], s["p"])
            ax.step(rec, prec, where="post", color=s["colour"], ls=s["ls"], lw=2,
                    label=f"{s['label']} (AP {average_precision_score(s['y'], s['p']):.2f})", zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall (sensitivity)")
        ax.set_ylabel("Precision (PPV)")
        panel_title(ax, ds, items)
        ax.legend(loc="lower left")
    save(fig, out, "fig3_precision_recall")


def fig_risk_by_label(series, out):
    rng = np.random.default_rng(42)
    widths = [max(len(series[d]), 1) for d in ("test", "erisk")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), constrained_layout=True, gridspec_kw={"width_ratios": widths})
    for ax, ds in zip(axes, ("test", "erisk")):
        items = series[ds]
        if not items:
            ax.set_axis_off()
            continue
        for t in THRESHOLDS:
            ax.axhline(t, color=GREY, lw=1.4 if t == 0.25 else 0.8, ls="-" if t == 0.25 else "--", zorder=1)
            ax.text(len(items) - 0.4, t, f" {t:.2f}" + (" (main)" if t == 0.25 else ""), color=INK2, fontsize=6.5,
                    va="center", ha="left", clip_on=False)
        for i, s in enumerate(items):
            for lab, dx in ((0, -0.2), (1, 0.2)):
                p = s["p"][s["y"] == lab]
                x = i + dx + rng.uniform(-0.09, 0.09, len(p))
                ax.scatter(x, p, s=11, color=s["colour"] if lab else "white", edgecolor=s["colour"], linewidth=0.8,
                           alpha=0.85, zorder=3)
                if len(p):
                    q1, med, q3 = np.percentile(p, [25, 50, 75])
                    ax.plot([i + dx - 0.13, i + dx + 0.13], [med, med], color=INK, lw=2, zorder=4,
                            solid_capstyle="round")
                    ax.plot([i + dx, i + dx], [q1, q3], color=INK, lw=1, zorder=4)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([SHORT[s["label"]] for s in items], fontsize=7.5)
        ax.set_xlim(-0.6, len(items) - 0.4)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Predicted risk")
        panel_title(ax, ds, items)
    handles = [Line2D([], [], ls="none", marker="o", mfc="white", mec=INK2, ms=5, label="Below the cut-off (left)"),
               Line2D([], [], ls="none", marker="o", mfc=INK2, mec=INK2, ms=5, label="At or above the cut-off (right)"),
               Line2D([], [], color=INK, lw=2, label="Median (bar) and middle half (line)"),
               Line2D([], [], color=GREY, lw=1, ls="--", label="Decision thresholds")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=7)
    save(fig, out, "fig4_risk_by_label")


def result_row(res, files, config=None):
    path = next((res / f for f in files if (res / f).exists()), None)
    if path is None:
        return None, files[0]
    df = pd.read_csv(path)
    row = df[df["config"] == config] if config else df[df["config"].str.startswith("llm_")]
    return (row.iloc[0] if len(row) else None), path.name


def fig_forest(res, out, model):
    rows_spec = [
        ("test", "Locked model", BLUE, "o", ["test_results.csv"], model),
        ("test", "LLM (Gemma 4 12B)", ORANGE, "o", ["llm_test_sensitivity_results.csv", "llm_test_results.csv"], None),
        ("test", "LLM, reasoning off", ORANGE, "D", ["llm_test_nothink_results.csv"], None),
        ("erisk", "Locked model (one-shot)", BLUE, "o", ["erisk_transfer_results.csv"], model),
        ("erisk", "LLM (Gemma 4 12B)", ORANGE, "o", ["llm_erisk_sensitivity_results.csv", "llm_erisk_results.csv"],
         None),
        ("erisk", "LLM, reasoning off", ORANGE, "D", ["llm_erisk_nothink_results.csv"], None),
        ("erisk", "Recalibrated (secondary)", AQUA, "o", ["erisk_recalibration_results.csv"],
         f"{model}_recal_intercept"),
        ("erisk", "Reference: eRisk prevalence (CV)", GREY, "s", ["erisk_recalibration_results.csv"],
         "baseline_erisk_cv"),
    ]
    rows = []
    for ds, label, colour, marker, files, config in rows_spec:
        r, name = result_row(res, files, config)
        if r is not None:
            rows.append((ds, label, colour, marker, r))
    if not rows:
        print("  fig5_forest skipped: no *_results.csv files")
        return
    # Position rows top to bottom with a gap between the two datasets.
    ypos, y, last = [], 0, None
    for ds, *_ in rows:
        if last is not None and ds != last:
            y += 1.2
        ypos.append(-y)
        y, last = y + 1, ds
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.33 * y + 1.3), sharey=True, constrained_layout=True)
    for ax, (key, title, ref, ref_label) in zip(axes, [
            ("brier_skill", "Brier skill score", 0, "0 = no better than the base rate"),
            ("roc_auc", "ROC-AUC", 0.5, "0.5 = chance")]):
        ax.axvline(ref, color=GREY, lw=1, ls=":", zorder=1)
        for (ds, label, colour, marker, r), yy in zip(rows, ypos):
            v = r.get(key)
            if pd.isna(v):
                continue
            lo, hi = r.get(f"{key}_lo"), r.get(f"{key}_hi")
            if not pd.isna(lo):
                ax.plot([lo, hi], [yy, yy], color=colour, lw=2, solid_capstyle="round", zorder=2)
            hollow = marker == "D"
            ax.plot(v, yy, marker=marker, ms=7, color=colour, mfc="white" if hollow else colour, mec=colour,
                    mew=1.6, ls="none", zorder=3)
            right = hi if not pd.isna(hi) else v
            ax.text(right, yy, f"  {v:.2f}", fontsize=6.5, color=INK2, ha="left", va="center")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.text(ref, ypos[-1] - 0.85, ref_label, fontsize=6.5, color=GREY, ha="left", va="top")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([label for _, label, *_ in rows])
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylim(ypos[-1] - 1.3, 1.0)
    for ds in ("test", "erisk"):
        ys = [yy for (d, *_), yy in zip(rows, ypos) if d == ds]
        if ys:
            axes[0].annotate("DAIC-WOZ test" if ds == "test" else "eRisk", xy=(-0.02, ys[0] + 0.75), ha="right",
                             xycoords=("axes fraction", "data"), fontsize=7.5, fontweight="bold", color=INK,
                             annotation_clip=False)
    fig.text(0.01, -0.07, "Brier skill score is against giving everyone the training prevalence (0.30). "
             "Lines: 95% bootstrap intervals.\nDiamonds: reasoning switched off (secondary). "
             "Recalibrated rows are fitted inside eRisk with cross-validation (secondary).", fontsize=7, color=INK2)
    save(fig, out, "fig5_forest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--model", default=LOCKED, help="the locked model's config name")
    args = ap.parse_args()
    res = Path(args.results)
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)

    series, missing = load_series(res, args.model)
    for ds in ("test", "erisk"):
        print(f"{ds}: " + (", ".join(s["file"] for s in series[ds]) or "no prediction files"))
    if missing:
        print("Not found (skipped): " + ", ".join(missing))
    if series["test"] or series["erisk"]:
        fig_calibration(series, out)
        fig_roc(series, out)
        fig_pr(series, out)
        fig_risk_by_label(series, out)
    fig_forest(res, out, args.model)
    print(f"\nFigures in {out}")


if __name__ == "__main__":
    main()
