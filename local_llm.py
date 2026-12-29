"""Step 4: a local LLM as a zero-shot comparison arm (Healthcare Analytics article only).

Decisions 14 to 19 (14 Nov): one model (Gemma 4 12B), zero-shot, a comparison arm that is NOT a candidate
in the dev selection. The prompts below were written and frozen (18 Nov) before any dev result.

Idea: the LLM reads one participant's turns and rates the 8 PHQ-8 symptoms 0-3. No training.
The 8 ratings are summed and rescaled to a probability of PHQ-8 >= 10 on the training data
(same unpenalised Platt step as the dimensional models), so the output is scored like every other
configuration. The LLM never sees a label; only that two-number conversion uses the training labels.

The LLM must run on the local machine (Ollama). The licence forbids sending transcripts anywhere else, so
this script refuses any address that is not localhost, and it never prints or saves the LLM's reply
(a reply can quote the interview). Only the 8 numbers per participant are kept.

Plumbing test, no LLM needed (random ratings, numbers mean nothing):
    python local_llm.py --root fake_daic --backend mock
Real runs, with Ollama running (ollama pull gemma4:12b):
    python local_llm.py --root DAIC --backend ollama                                  (dev)
    python local_llm.py --root DAIC --backend ollama --eval test --i-am-sure          (test, once)
    python local_llm.py --root DAIC --erisk ERISK --backend ollama --eval erisk --i-am-sure   (eRisk, once)
eRisk works like run_erisk.py: the Platt step is fitted on DAIC-WOZ train+dev, then eRisk is scored once.
Test and eRisk leave a lock in locks/ (llm_daic_test, llm_erisk), like the other one-shot runs.
"""
import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from daic_io import ITEMS, load_dataset
from run_comparison import bootstrap_ci, metrics
from run_record import check_lock, make_record, write_lock, write_record

SEED = 42
OLLAMA_URL = "http://localhost:11434/api/chat"

# MODEL: the Ollama model tag (decision 19). About 8 GB, so it fits a 16 GB card with the context.
# Record the exact version in the methods: `ollama show gemma4:12b` prints it, and this script
# saves the model digest next to the results.
MODEL = "gemma4:12b"
# CONTEXT_TOKENS: how much text the model reads at once. Ollama's own default is small and it silently
# drops what does not fit, so it is set here and checked: the script stops if an interview is too long.
# Decision 16: interviews are never cut.
CONTEXT_TOKENS = 32768
TOKENS_PER_WORD = 2         # deliberately high estimate for the length check
# ---------- the prompts (frozen 18 Nov, before any dev result; do not edit) ----------
# Every reworded prompt compared on dev would be a tuning step, so the wording is fixed. {transcript} is
# replaced by the turns. The reply must be JSON with the 8 keys in ITEMS, each 0-3.
SYSTEM_PROMPT = """You are a clinical psychologist specialised in detecting markers of depression from text. You reply with JSON only."""
USER_PROMPT = """The participant's responses:

{transcript}

Above are one participant's responses to a clinical interview. The interviewer's questions have been removed, so that you rate the participant's own words and not the content of the questions.

Carefully study the responses and infer how this person would score on the PHQ-8 questionnaire:

Over the last 2 weeks, how often have you been bothered by any of the following problems?

1. Little interest or pleasure in doing things
2. Feeling down, depressed, or hopeless
3. Trouble falling or staying asleep, or sleeping too much
4. Feeling tired or having little energy
5. Poor appetite or overeating
6. Feeling bad about yourself, or that you are a failure or have let yourself or your family down
7. Trouble concentrating on things, such as reading the newspaper or watching television
8. Moving or speaking so slowly that other people could have noticed, or the opposite, being so fidgety or restless that you have been moving around a lot more than usual

Rate each item on this scale:

0 = Not at all
1 = Several days
2 = More than half the days
3 = Nearly every day

If the responses give no evidence about an item, rate it 0.

Reply with this JSON only, each value a number from 0 to 3, no explanation:

{"PHQ8_NoInterest": 0, "PHQ8_Depressed": 0, "PHQ8_Sleep": 0, "PHQ8_Tired": 0, "PHQ8_Appetite": 0, "PHQ8_Failure": 0, "PHQ8_Concentrating": 0, "PHQ8_Moving": 0}"""
# The eRisk version: the same prompt with only the sentences that describe the text changed (posts, not an
# interview). Frozen together with the two above. {transcript} is replaced by the posts.
# The JSON example in a prompt can be written as is: {transcript} is the only placeholder (no .format()).
USER_PROMPT_ERISK = """The person's posts:
{transcript}

Above are one person's posts on Reddit, oldest first. Base your ratings mainly on the most recent posts.

Carefully study the posts and infer how this person would score on the PHQ-8 questionnaire:

Over the last 2 weeks, how often have you been bothered by any of the following problems?
1. Little interest or pleasure in doing things
2. Feeling down, depressed, or hopeless
3. Trouble falling or staying asleep, or sleeping too much
4. Feeling tired or having little energy
5. Poor appetite or overeating
6. Feeling bad about yourself, or that you are a failure or have let yourself or your family down
7. Trouble concentrating on things, such as reading the newspaper or watching television
8. Moving or speaking so slowly that other people could have noticed, or the opposite, being so fidgety or restless that you have been moving around a lot more than usual

Rate each item on this scale:
0 = Not at all
1 = Several days
2 = More than half the days
3 = Nearly every day

If the posts give no evidence about an item, rate it 0.

Reply with this JSON only, each value a number from 0 to 3, no explanation:
{"PHQ8_NoInterest": 0, "PHQ8_Depressed": 0, "PHQ8_Sleep": 0, "PHQ8_Tired": 0, "PHQ8_Appetite": 0, "PHQ8_Failure": 0, "PHQ8_Concentrating": 0, "PHQ8_Moving": 0}"""
# ---------- eRisk post histories that do not fit ----------
# DAIC-WOZ interviews are never cut (decision 16). Many eRisk users have far more posts than fit in
# CONTEXT_TOKENS, so a rule is needed. Used: "most_recent" = keep the newest posts that fit (the BDI-II
# asks about the last two weeks, and the answers were collected at the end of each history). The posts
# are then given oldest first. The number of users cut is printed and saved; report it.
ERISK_KEEP = "most_recent"


def check_ready(erisk=False):
    todo = [("SYSTEM_PROMPT", SYSTEM_PROMPT), ("USER_PROMPT", USER_PROMPT)] + \
        ([("USER_PROMPT_ERISK", USER_PROMPT_ERISK), ("ERISK_KEEP", ERISK_KEEP)] if erisk else [])
    missing = [n for n, v in todo if v is None]
    for n, v in todo:
        if n.startswith("USER_PROMPT") and v is not None and "{transcript}" not in v:
            raise SystemExit(f"{n} has no {{transcript}} placeholder, so the model would never see the text.")
    if missing:
        raise SystemExit(f"Write {', '.join(missing)} at the top of local_llm.py first.")


def build_messages(transcript, erisk=False):
    template = USER_PROMPT_ERISK if erisk else USER_PROMPT
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": template.replace("{transcript}", transcript)}]


def ask_ollama(transcript, attempt=0, erisk=False):
    if urlparse(OLLAMA_URL).hostname not in ("localhost", "127.0.0.1"):
        raise SystemExit("OLLAMA_URL is not on this PC. Transcripts must not leave it.")
    body = {"model": MODEL, "stream": False, "format": "json", **({"think": False} if NO_THINK else {}),
            "options": {"temperature": 0, "seed": SEED + attempt, "num_ctx": CONTEXT_TOKENS},
            "messages": build_messages(transcript, erisk)}
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read())
    if data.get("prompt_eval_count", 0) >= CONTEXT_TOKENS - 256:
        raise SystemExit("An interview filled the whole context, so part of it was probably dropped. Raise CONTEXT_TOKENS.")
    if NO_THINK and data.get("message", {}).get("thinking"):
        STILL_THOUGHT.append(1)  # --no-think was asked for but the model reasoned anyway (counted, reported)
    if data.get("done_reason") == "length":
        # Added 19 Nov: the reply (or the model's thinking before it) ran out of context. Counted and reported.
        CUT_OFF_REPLIES.append(1)
    return data["message"]["content"]


def model_digest():
    """The exact model version, from Ollama on this PC (decision 18). None if it cannot be read."""
    try:
        with urllib.request.urlopen(OLLAMA_URL.replace("/api/chat", "/api/tags"), timeout=10) as resp:
            tags = json.loads(resp.read()).get("models", [])
        return next((m.get("digest") for m in tags if m.get("name") == MODEL), None)
    except (OSError, ValueError):
        return None


def mock_llm(transcript, rng):
    """Stands in for the LLM so the plumbing can be tested. Random ratings, and now and then a broken reply."""
    if rng.random() < 0.15:
        return "sorry, I can't rate this"
    return json.dumps({item: int(rng.integers(0, 4)) for item in ITEMS})


def parse_ratings(reply):
    """8 ratings (0-3) from the reply, or None if the reply is not usable. Never prints the reply."""
    try:
        data = json.loads(re.search(r"\{.*\}", reply, flags=re.S).group(0))
        ratings = [int(data[item]) for item in ITEMS]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return ratings if all(0 <= r <= 3 for r in ratings) else None


# --no-think (19 Nov, secondary analysis, decision 31): ask Ollama to skip the model's reasoning step.
NO_THINK = False
STILL_THOUGHT = []
CUT_OFF_REPLIES = []   # attempts that stopped because the context was full (see ask_ollama)
MAX_WORDS = (CONTEXT_TOKENS - 2048) // TOKENS_PER_WORD   # room left for the prompt and the reply


def most_recent_that_fit(posts, dates, max_words=None):
    """eRisk only (ERISK_KEEP = "most_recent"): the newest posts whose words fit, given oldest first.
    Posts without a readable date count as oldest. Returns (text, was_cut)."""
    max_words = max_words or MAX_WORDS
    when = pd.to_datetime(pd.Series(list(dates), dtype="object"), errors="coerce", format="mixed")
    dated = [i for i in range(len(posts)) if not pd.isna(when[i])]
    newest_first = sorted(dated, key=lambda i: when[i], reverse=True) + [i for i in range(len(posts)) if pd.isna(when[i])]
    kept, words = [], 0
    for i in newest_first:
        n = len(posts[i].split())
        if words + n > max_words:
            break
        kept.append(i)
        words += n
    kept.sort(key=lambda i: newest_first.index(i), reverse=True)  # oldest first
    return "\n".join(posts[i] for i in kept), len(kept) < len(posts)


def rate_participants(d, backend, cache_path, erisk=False):
    """One row of 8 ratings per participant. Saved as it goes, so a stopped run can resume.
    Returns (ratings, number of participants whose text was cut; always 0 for DAIC-WOZ)."""
    cache = pd.read_csv(cache_path, dtype={"participant_id": str}) if cache_path.exists() \
        else pd.DataFrame(columns=["participant_id"] + ITEMS)
    done = set(cache["participant_id"].astype(str))
    rng = np.random.default_rng(SEED)
    n_cut = 0
    dates = d["post_dates"] if erisk else [None] * len(d)
    for pid, turns, when in zip(d["participant_id"].astype(str), d["turns"], dates):
        if erisk:
            text, cut = most_recent_that_fit(turns, when)
            n_cut += cut
        else:
            text = "\n".join(turns)
        if pid in done:
            continue
        if len(text.split()) * TOKENS_PER_WORD > CONTEXT_TOKENS - 1024:
            raise SystemExit(f"Participant {pid}: the interview may not fit in CONTEXT_TOKENS. Raise it (interviews are never cut).")
        ratings = None
        for attempt in range(2):  # decision 17: one retry (with another seed, or the reply would be identical)
            ratings = parse_ratings(mock_llm(text, rng) if backend == "mock" else ask_ollama(text, attempt, erisk))
            if ratings:
                break
        cache.loc[len(cache)] = [pid] + (ratings or [np.nan] * len(ITEMS))
        cache.to_csv(cache_path, index=False)
    cache["participant_id"] = cache["participant_id"].astype(str)
    ids = pd.DataFrame({"participant_id": d["participant_id"].astype(str)})
    return ids.merge(cache, on="participant_id", how="left")[ITEMS].astype(float), n_cut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="DAIC-WOZ folder")
    ap.add_argument("--eval", choices=["dev", "test", "erisk"], default="dev")
    ap.add_argument("--erisk", help="eRisk folder (with --eval erisk)")
    ap.add_argument("--i-am-sure", action="store_true", help="required for --eval test and --eval erisk")
    ap.add_argument("--backend", choices=["mock", "ollama"], required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-think", action="store_true",
                    help="secondary analysis: reasoning switched off; own ratings, results and locks (*_nothink)")
    args = ap.parse_args()
    erisk = args.eval == "erisk"
    global NO_THINK
    NO_THINK = args.no_think
    suffix = "_nothink" if NO_THINK else ""
    if args.eval != "dev" and not args.i_am_sure:
        raise SystemExit(f"{args.eval} is scored once, when the prompt is frozen. Add --i-am-sure to proceed.")
    if erisk and not args.erisk:
        raise SystemExit("Give the eRisk folder with --erisk.")
    if args.backend == "ollama":
        check_ready(erisk)
    if erisk and ERISK_KEEP not in (None, "most_recent"):
        raise SystemExit('ERISK_KEEP can only be "most_recent" for now.')
    # The locks only apply to real runs; a mock run tests the plumbing and leaves nothing behind.
    lock_name = {"test": "llm_daic_test", "erisk": "llm_erisk"}.get(args.eval) if args.backend == "ollama" else None
    lock_name = lock_name + suffix if lock_name else None
    if lock_name:
        check_lock(lock_name)

    df = load_dataset(args.root)
    df = df[df["has_transcript"]].reset_index(drop=True)
    train_splits = ["train"] if args.eval == "dev" else ["train", "dev"]
    d_tr = df[df["split"].isin(train_splits)].reset_index(drop=True)
    if erisk:
        from erisk_io import BINARY_CUTOFF, load_erisk
        d_ev = load_erisk(args.erisk)
        d_ev = d_ev[d_ev["has_transcript"]].reset_index(drop=True)
    else:
        d_ev = df[df["split"] == args.eval].reset_index(drop=True)
    y_ev = d_ev["binary"].values.astype(int)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    # The ratings file is named after the model AND the prompt, so a reworded prompt never reuses old ratings.
    prompt_id = hashlib.sha256(f"{SYSTEM_PROMPT}|{USER_PROMPT}|{USER_PROMPT_ERISK}".encode()).hexdigest()[:8]
    tag = "mock" if args.backend == "mock" else re.sub(r"[^A-Za-z0-9]+", "-", str(MODEL)) + "-" + prompt_id
    tag += "-nothink" if NO_THINK else ""
    cache_path = out / f"llm_ratings_{tag}.csv"  # ids + 8 numbers, no text
    r_tr, _ = rate_participants(d_tr, args.backend, cache_path)
    r_ev, n_cut = rate_participants(d_ev, args.backend, out / f"llm_ratings_{tag}_erisk.csv" if erisk else cache_path,
                                    erisk=erisk)
    ok_tr, ok_ev = r_tr.notna().all(axis=1).values, r_ev.notna().all(axis=1).values
    print(f"Rated {len(r_tr) + len(r_ev)} participants; unusable after one retry: "
          f"{int((~ok_tr).sum())} in training, {int((~ok_ev).sum())} in {args.eval}  (report these numbers)")
    if NO_THINK:
        print(f"Reasoning switched off (--no-think). Replies that still contained reasoning: {len(STILL_THOUGHT)}"
              "  (report this number; if it is not 0, the switch did not work for this model)")
    if CUT_OFF_REPLIES:
        print(f"Attempts that stopped because the context was full (thinking or reply cut off): {len(CUT_OFF_REPLIES)}"
              "  (see llm_sensitivity.py)")
    if erisk:
        print(f"eRisk users whose post history was cut to the most recent posts that fit: {n_cut} of {len(d_ev)}"
              f"  (report this number; positives at BDI-II >= {BINARY_CUTOFF}: {y_ev.sum()})")

    prevalence = d_tr["binary"].mean()
    # Decision 15: summed ratings (0-24) become a probability with an unpenalised Platt step, fitted on the
    # training participants with usable ratings. The LLM itself is not trained.
    platt = LogisticRegression(C=np.inf).fit(r_tr[ok_tr].sum(axis=1).values.reshape(-1, 1),
                                             d_tr["binary"].values[ok_tr])
    # Decision 17: a participant without usable ratings gets the training base rate.
    p = np.full(len(d_ev), prevalence)
    p[ok_ev] = platt.predict_proba(r_ev[ok_ev].sum(axis=1).values.reshape(-1, 1))[:, 1]

    name = f"llm_{tag}"
    row = {"config": name, **metrics(y_ev, p, prevalence), **bootstrap_ci(y_ev, p, prevalence)}
    print(f"  {name:32s} PR-AUC {row['pr_auc']:.3f}  ROC-AUC {row['roc_auc']:.3f}  Brier {row['brier']:.3f}"
          f"  BSS {row['brier_skill']:.3f}  cal-int {row['cal_intercept']:.2f}  cal-slope {row['cal_slope']:.2f}")
    stem = f"llm_{args.eval}{suffix}"
    pd.DataFrame([row]).round(4).to_csv(out / f"{stem}_results.csv", index=False)
    pd.DataFrame({"participant_id": d_ev["participant_id"], "y": y_ev, name: p}).to_csv(
        out / f"{stem}_predictions.csv", index=False)
    record = make_record(args, model=MODEL, model_digest=model_digest() if args.backend == "ollama" else None,
                         prompt_id=prompt_id, context_tokens=CONTEXT_TOKENS, think=not NO_THINK,
                         replies_cut_off=len(CUT_OFF_REPLIES), replies_still_thought=len(STILL_THOUGHT),
                         erisk_keep=ERISK_KEEP if erisk else None, n_cut=int(n_cut), fit_on=train_splits,
                         n_fit=len(d_tr), n_eval=len(d_ev), positives_eval=int(y_ev.sum()),
                         prevalence_fit=round(float(prevalence), 4),
                         unusable_fit=int((~ok_tr).sum()), unusable_eval=int((~ok_ev).sum()),
                         platt_coef=float(platt.coef_[0, 0]), platt_intercept=float(platt.intercept_[0]))
    write_record(out, stem, record)
    print(f"\nSaved {out / (stem + '_results.csv')} and {stem}_run_record.json")
    if lock_name:
        print(f"{args.eval} scored once; lock written: {write_lock(lock_name, record)}")


if __name__ == "__main__":
    main()
