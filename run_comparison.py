"""Step 2: the comparison. 2 representations x 2 framings x 3 imbalance settings = 12 configurations.

Development mode (default): fit on train, score on dev. Use this as often as you like.
    python run_comparison.py --root PATH --reps tfidf

Final mode: fit on train+dev, score on the test set ONCE, when the method is frozen.
    python run_comparison.py --root PATH --eval test --i-am-sure

Results go to results/<eval>_results.csv and results/<eval>_predictions.csv (ids + probabilities, no text).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from daic_io import ITEMS, load_dataset
from run_record import check_lock, make_record, write_lock, write_record

SEED = 42
C_GRID = [0.01, 0.1, 1, 10]


# ---------- representations ----------
def tfidf_vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")


def tfidf_features(train_text, eval_text):
    """The texts themselves. The vectorizer is a step of the classifier pipeline (make_classifier), so in
    the tuning folds it is fitted on the four training parts only (code finding D, fixed 16 Nov)."""
    return np.asarray(train_text, dtype=object), np.asarray(eval_text, dtype=object)


def embedding_features(train_turns, eval_turns, model_name):
    """Mean of utterance embeddings, so long interviews aren't truncated."""
    from sentence_transformers import SentenceTransformer  # optional dependency
    model = SentenceTransformer(model_name)

    def embed(all_turns):
        out = []
        for turns in all_turns:
            vecs = model.encode(turns or [""], normalize_embeddings=True, show_progress_bar=False)
            out.append(vecs.mean(axis=0))
        return np.vstack(out)

    return embed(train_turns), embed(eval_turns)


# ---------- one binary classifier, tuned by inner CV on the Brier score ----------
# Decision 4 (14 Nov): C is tuned on the Brier score, the quantity behind the Brier skill score
# that later selects the model. sklearn maximises, so it uses the negative Brier score.
def make_classifier(imbalance, rep="embed"):
    """For rep="tfidf" the pipeline starts with the vectorizer, so every tuning fold builds its word list
    from its own training part: the held-out part's words never influence the choice of C."""
    lr = LogisticRegression(max_iter=5000, class_weight="balanced" if imbalance == "weights" else None)
    steps = [("tfidf", tfidf_vectorizer())] if rep == "tfidf" else []
    if imbalance == "smote":
        from imblearn.over_sampling import SMOTE  # optional dependency
        from imblearn.pipeline import Pipeline as ImbPipeline
        pipe = ImbPipeline(steps + [("smote", SMOTE(random_state=SEED, k_neighbors=3)), ("lr", lr)])
    else:
        pipe = Pipeline(steps + [("lr", lr)])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, {"lr__C": C_GRID}, scoring="neg_brier_score", cv=cv)


def fit_predict(X_tr, y_tr, X_ev, imbalance, rep="embed"):
    clf = make_classifier(imbalance, rep).fit(X_tr, y_tr)
    return clf, clf.predict_proba(X_ev)[:, 1]


# ---------- framings ----------
def categorical(X_tr, d_tr, X_ev, imbalance, rep="embed"):
    """Returns the predicted probabilities and the chosen C (for the run record)."""
    clf, p = fit_predict(X_tr, d_tr["binary"].values, X_ev, imbalance, rep)
    return p, {"C": clf.best_params_["lr__C"]}


def dimensional(X_tr, d_tr, X_ev, imbalance, rep="embed"):
    """One model per PHQ-8 item (score >= 2 = present); risk = sum of the 8 probabilities,
    rescaled to a probability of PHQ-8 >= 10 with Platt scaling fitted on out-of-fold train scores.
    Decision 5 (14 Nov): only this framing has a Platt step, and it is fitted without a penalty."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_sum, ev_sum, chosen = np.zeros(X_tr.shape[0]), np.zeros(X_ev.shape[0]), {}
    for item in ITEMS:
        y = (d_tr[item].values >= 2).astype(int)
        if y.sum() < 6:  # too rare to model: contributes its base rate
            oof_sum += y.mean()
            ev_sum += y.mean()
            chosen[item] = f"base rate ({int(y.sum())} positives)"
            continue
        clf, p_ev = fit_predict(X_tr, y, X_ev, imbalance, rep)
        chosen[item] = clf.best_params_["lr__C"]
        ev_sum += p_ev
        oof_sum += cross_val_predict(clf.best_estimator_, X_tr, y, cv=cv, method="predict_proba")[:, 1]
    platt = LogisticRegression(C=np.inf).fit(oof_sum.reshape(-1, 1), d_tr["binary"].values)
    return platt.predict_proba(ev_sum.reshape(-1, 1))[:, 1], {"C_per_item": chosen,
                                                               "platt": [float(platt.intercept_[0]), float(platt.coef_[0, 0])]}


# ---------- metrics with bootstrap intervals ----------
def calibration_intercept_slope(y, p, eps=1e-6):
    """Weak calibration (Van Calster et al. 2019). Ideal: intercept 0, slope 1.
    Slope: logistic regression of y on logit(p). Slope < 1 = risks too extreme, > 1 = too timid.
    Intercept (calibration-in-the-large): fitted with the slope fixed at 1.
    Intercept < 0 = risks too high on average, > 0 = too low."""
    p = np.clip(p, eps, 1 - eps)
    lp = np.log(p / (1 - p))
    if np.std(lp) < 1e-8:  # same risk for everyone: slope undefined
        slope = np.nan
    else:
        slope = LogisticRegression(C=np.inf).fit(lp.reshape(-1, 1), y).coef_[0, 0]
    # Intercept: solve sum(y - expit(a + lp)) = 0 for a. The left side falls steadily as a grows, so a
    # bracketed root search always finds it (an undamped Newton step can overshoot and run off to +-1e14
    # when the risks are far from the observed rate; fixed 17 Nov, decision 26).
    y = np.asarray(y)
    if y.min() == y.max():  # one class only: no finite intercept
        return np.nan, slope
    score = lambda a: (y - expit(a + lp)).sum()
    lo, hi = -10.0, 10.0
    while score(lo) < 0:
        lo *= 2
    while score(hi) > 0:
        hi *= 2
    a = brentq(score, lo, hi, xtol=1e-10)
    return a, slope


def metrics(y, p, prevalence):
    brier = brier_score_loss(y, p)
    cal_int, cal_slope = calibration_intercept_slope(y, p)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p), "brier": brier,
            # skill vs giving everyone the training prevalence: 0 = no better, 1 = perfect
            "brier_skill": 1 - brier / brier_score_loss(y, np.full(len(y), prevalence)),
            "cal_intercept": cal_int, "cal_slope": cal_slope}


def bootstrap_ci(y, p, prevalence, n=2000):
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        draws.append(metrics(y[idx], p[idx], prevalence))
    draws = pd.DataFrame(draws)
    return {f"{k}_lo": draws[k].quantile(0.025) for k in draws} | {f"{k}_hi": draws[k].quantile(0.975) for k in draws}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--eval", choices=["dev", "test"], default="dev")
    ap.add_argument("--i-am-sure", action="store_true", help="required for --eval test")
    ap.add_argument("--reps", nargs="+", default=["tfidf", "embed"], choices=["tfidf", "embed"])
    ap.add_argument("--framings", nargs="+", default=["categorical", "dimensional"])
    ap.add_argument("--imbalance", nargs="+", default=["none", "weights", "smote"])
    ap.add_argument("--embed-model", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.eval == "test" and not args.i_am_sure:
        raise SystemExit("The test set is scored once, when the method is frozen. Add --i-am-sure to proceed.")
    if args.eval == "test":
        check_lock("daic_test")

    df = load_dataset(args.root)
    df = df[df["has_transcript"]].reset_index(drop=True)
    train_splits = ["train"] if args.eval == "dev" else ["train", "dev"]
    d_tr = df[df["split"].isin(train_splits)].reset_index(drop=True)
    d_ev = df[df["split"] == args.eval].reset_index(drop=True)
    y_ev = d_ev["binary"].values.astype(int)
    print(f"Fit on {train_splits} (n={len(d_tr)}), score on {args.eval} (n={len(d_ev)}, positives={y_ev.sum()})")

    rows, preds, chosen = [], {"participant_id": d_ev["participant_id"], "y": y_ev}, {}
    prevalence = d_tr["binary"].mean()
    rows.append({"config": "baseline_prevalence", **metrics(y_ev, np.full(len(y_ev), prevalence), prevalence)})

    for rep in args.reps:
        if rep == "tfidf":
            X_tr, X_ev = tfidf_features(d_tr["text"], d_ev["text"])
        else:
            X_tr, X_ev = embedding_features(d_tr["turns"], d_ev["turns"], args.embed_model)
        for framing in args.framings:
            for imb in args.imbalance:
                name = f"{rep}_{framing}_{imb}"
                p, chosen[name] = (categorical if framing == "categorical" else dimensional)(X_tr, d_tr, X_ev, imb, rep)
                preds[name] = p
                rows.append({"config": name, **metrics(y_ev, p, prevalence), **bootstrap_ci(y_ev, p, prevalence)})
                r = rows[-1]
                print(f"  {name:32s} PR-AUC {r['pr_auc']:.3f}  ROC-AUC {r['roc_auc']:.3f}  Brier {r['brier']:.3f}"
                      f"  BSS {r['brier_skill']:.3f}  cal-int {r['cal_intercept']:.2f}  cal-slope {r['cal_slope']:.2f}")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(out / f"{args.eval}_results.csv", index=False)
    pd.DataFrame(preds).to_csv(out / f"{args.eval}_predictions.csv", index=False)
    record = make_record(args, seed=SEED, c_grid=C_GRID, fit_on=train_splits, n_fit=len(d_tr),
                         n_eval=len(d_ev), positives_eval=int(y_ev.sum()), prevalence_fit=round(float(prevalence), 4),
                         chosen_settings=chosen)
    write_record(out, args.eval, record)
    if args.eval == "test":
        print(f"Test set scored once; lock written: {write_lock('daic_test', record)}")
    print(f"\nSaved {out / (args.eval + '_results.csv')} and {args.eval}_run_record.json")


if __name__ == "__main__":
    main()
