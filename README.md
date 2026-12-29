# Calibrated depression screening from interview text (ML course version): code

Code for the ML course version of the study, on DAIC-WOZ only. It answers three questions:

1. Which text representation (TF-IDF or sentence embeddings), outcome framing (categorical PHQ-8 ≥ 10, or
   dimensional: the 8 PHQ-8 items) and imbalance handling (none, class weights, SMOTE) gives the best-calibrated
   probability of PHQ-8 ≥ 10, judged by the Brier skill score on the development set?
2. How does the chosen ("locked") model do on the held-out test set, scored once?
3. How does a local, zero-shot LLM (Gemma 4 12B through Ollama, reasoning switched off) compare on the same people?

**No data are included.** DAIC-WOZ is a licensed dataset and cannot be redistributed. Request it from the
University of Southern California Institute for Creative Technologies. Results files hold participant ids and
probabilities only, and are not included either.

Every script prints counts and metrics, never text from the interviews. The LLM script refuses any address that is
not localhost, so no text leaves the machine.

## Setup

Python 3.12 or later.

```
python -m venv .venv
.venv\Scripts\activate            (Windows)    or    source .venv/bin/activate
pip install -r requirements.txt
```

The sentence-embedding model (`sentence-transformers/all-mpnet-base-v2`) is downloaded on first use.
For the LLM arm only: install [Ollama](https://ollama.com) and run `ollama pull gemma4:12b`.
The study's runs used a 16 GB GPU; the embeddings also run on CPU.

## Try it without the data

The fake data have the same layout as the real data but random words, so the numbers mean nothing.

```
python make_fake_daic.py
python run_comparison.py --root fake_daic --reps tfidf
python run_comparison.py --root fake_daic --reps tfidf --eval test --i-am-sure
python local_llm.py --root fake_daic --backend mock --no-think --eval test --i-am-sure
python make_ml_course.py --model tfidf_dimensional_smote
```

## Run order (real data)

`DAIC` is the clean DAIC-WOZ folder made in step 0. Results go to `results/`.

| Step | Command | What it produces |
|---|---|---|
| 0 | `python prepare_daic.py --download DAIC_DOWNLOAD --out DAIC` | Participant turns only (interviewer removed), plus the split files |
| 1 | `python check_data.py --root DAIC` | Counts per split, prevalence, gender, symptom rates |
| 2 | `python run_comparison.py --root DAIC` | Development: the 12 configurations fitted on train, scored on dev. The highest Brier skill score selects the model |
| 3 | `python run_comparison.py --root DAIC --eval test --i-am-sure` | Test set, scored once: fitted on train+dev |
| 4 | `python local_llm.py --root DAIC --backend ollama --no-think`, then the same with `--eval test --i-am-sure` | LLM arm, reasoning off: 8 PHQ-8 ratings per person, summed, Platt step fitted on the training data |
| 5 | `python thresholds.py --predictions results/<name>_predictions.csv` | Sensitivity, specificity, PPV, NPV, F1 at 0.25 (main), 0.20 and 0.33 |
| 6 | `python make_tables.py` | `results/tables.md` |
| 7 | `python make_ml_course.py` | The course paper's four figures (PNG and PDF) and the paired bootstrap (LLM minus locked model, test set) in `results/ml_course/` |

Steps 5 to 7 read the saved predictions only: nothing is refitted.

## Fixed in advance

- Seed 42 throughout. C tuned over {0.01, 0.1, 1, 10} by 5-fold stratified CV on the Brier score.
- Brier skill score against a model that gives everyone the training prevalence.
- Bootstrap 95% intervals: 2,000 resamples of participants.
- Thresholds from a cost ratio (a miss counts as N false alarms, t = 1/(1+N)): 0.25 main, 0.20 and 0.33 as checks.
- LLM: `gemma4:12b`, temperature 0, reasoning off, one retry with another seed, then the training base rate. The
  prompts in `local_llm.py` were frozen before any development result.

## One-shot runs

The test set is meant to be scored once. Each one-shot run writes a lock file to `locks/`, and a second run stops.
Every scoring run also writes `<name>_run_record.json` next to its results: date, command, settings, library
versions, code version and counts.

## Scope

This is a cut-down version of a larger study. The eRisk external test and the LLM with reasoning on are not part of
the course paper, so their scripts are left out here. `local_llm.py`, `make_figures.py` and `paired_comparison.py`
still contain eRisk options; those parts are skipped when the eRisk files are absent.

Code written with help from Claude (Anthropic).

## Licence

MIT, see `LICENSE`.
