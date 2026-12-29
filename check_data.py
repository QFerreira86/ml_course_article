"""Step 1: check the data is complete. Prints counts only, never any text.

    python check_data.py --root PATH_TO_DAIC_WOZ
"""
import argparse

from daic_io import ITEMS, load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
args = ap.parse_args()

df = load_dataset(args.root)
df["n_turns"] = df["turns"].apply(len)
df["n_words"] = df["text"].str.split().apply(len)

print("\n== Participants per split ==")
print(df.groupby("split").agg(
    participants=("participant_id", "size"),
    with_transcript=("has_transcript", "sum"),
    phq8_ge_10=("binary", "sum"),
).assign(prevalence=lambda x: (x.phq8_ge_10 / x.participants).round(3)))

print("\n== Gender (count; coding as in the label file) ==")
print(df.groupby(["split", "gender"]).size().unstack(fill_value=0))

print("\n== Participant words per interview ==")
print(df.groupby("split")["n_words"].describe()[["mean", "min", "50%", "max"]].round(0))

items = [c for c in ITEMS if c in df.columns]
if items:
    print("\n== Symptom present (item score >= 2), train+dev ==")
    td = df[df["split"].isin(["train", "dev"])]
    print((td[items] >= 2).mean().round(3).to_string())

missing = df.loc[~df["has_transcript"], "participant_id"].tolist()
print(f"\nMissing transcripts: {len(missing)} {missing[:10]}")
