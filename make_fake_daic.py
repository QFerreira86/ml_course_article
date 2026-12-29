"""Make a fake DAIC-WOZ-shaped folder so the code can be tested without the real data.
The text is random words with a weak planted signal; the numbers it produces mean nothing.

    python make_fake_daic.py --out fake_daic
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from daic_io import ITEMS, SPLIT_FILES

NEUTRAL = "yeah um i went work weekend family good okay movies city friends cooking travel music".split()
LOW = "tired sleep hard alone nothing worse sad hopeless stuck exhausted".split()

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="fake_daic")
args = ap.parse_args()
rng = np.random.default_rng(0)
root = Path(args.out)
root.mkdir(exist_ok=True)

ids = np.arange(300, 489)
splits = np.array(["train"] * 107 + ["dev"] * 35 + ["test"] * 47)
for split in SPLIT_FILES:
    rows = []
    for pid in ids[splits == split]:
        severity = rng.beta(1.2, 3)
        items = rng.binomial(3, severity, size=8)
        score = int(items.sum())
        rows.append({"Participant_ID": pid, "PHQ8_Binary": int(score >= 10), "PHQ8_Score": score,
                     "Gender": int(rng.integers(0, 2)), **dict(zip(ITEMS, items))})
        turns = []
        for _ in range(rng.integers(40, 90)):
            words = [rng.choice(LOW) if rng.random() < 0.25 * severity else rng.choice(NEUTRAL)
                     for _ in range(rng.integers(3, 15))]
            turns += [("Ellie", "how are you doing today"), ("Participant", " ".join(words))]
        folder = root / f"{pid}_P"
        folder.mkdir(exist_ok=True)
        pd.DataFrame([(i, i + 1, s, v) for i, (s, v) in enumerate(turns)],
                     columns=["start_time", "stop_time", "speaker", "value"]).to_csv(
            folder / f"{pid}_TRANSCRIPT.csv", sep="\t", index=False)
    df = pd.DataFrame(rows)
    if split == "test":  # the real test file has fewer columns and different names
        df = df[["Participant_ID", "PHQ8_Binary", "PHQ8_Score", "Gender"]].rename(
            columns={"PHQ8_Binary": "PHQ_Binary", "PHQ8_Score": "PHQ_Score"})
    df.to_csv(root / SPLIT_FILES[split], index=False)
print(f"Fake data written to {root}/")
