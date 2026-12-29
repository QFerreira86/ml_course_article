"""Load DAIC-WOZ splits and participant-only text.

Expected layout (official DAIC-WOZ download, or the fake copy from make_fake_daic.py):
    <root>/train_split_Depression_AVEC2017.csv
    <root>/dev_split_Depression_AVEC2017.csv
    <root>/full_test_split.csv
    <root>/<id>_P/<id>_TRANSCRIPT.csv      (tab-separated: start_time, stop_time, speaker, value)
Transcripts may also sit directly in <root> or in any subfolder; they are found by name.
"""
import re
from pathlib import Path

import pandas as pd

SPLIT_FILES = {
    "train": "train_split_Depression_AVEC2017.csv",
    "dev": "dev_split_Depression_AVEC2017.csv",
    "test": "full_test_split.csv",
}

# The test file uses PHQ_ instead of PHQ8_ in some releases.
ALIASES = {
    "participant_id": ["Participant_ID", "participant_id"],
    "binary": ["PHQ8_Binary", "PHQ_Binary"],
    "score": ["PHQ8_Score", "PHQ_Score"],
    "gender": ["Gender", "gender"],
}

ITEMS = ["PHQ8_NoInterest", "PHQ8_Depressed", "PHQ8_Sleep", "PHQ8_Tired",
         "PHQ8_Appetite", "PHQ8_Failure", "PHQ8_Concentrating", "PHQ8_Moving"]


def _pick(df, key):
    for name in ALIASES[key]:
        if name in df.columns:
            return df[name]
    return None


def load_split(root, split):
    path = Path(root) / SPLIT_FILES[split]
    raw = pd.read_csv(path)
    df = pd.DataFrame({"participant_id": _pick(raw, "participant_id").astype(int)})
    for key in ["binary", "score", "gender"]:
        col = _pick(raw, key)
        if col is not None:
            df[key] = col.values
    for item in ITEMS:
        if item in raw.columns:
            df[item] = raw[item].values
    df["split"] = split
    return df


def find_transcripts(root):
    """Real transcripts only (skips macOS "._300_TRANSCRIPT.csv" copies and __MACOSX folders)."""
    out = {}
    for p in Path(root).rglob("*_TRANSCRIPT.csv"):
        m = re.match(r"^(\d+)_TRANSCRIPT\.csv$", p.name)
        if m and "__MACOSX" not in p.parts:
            out[int(m.group(1))] = p
    return out


def participant_turns(path):
    """Participant utterances only (Burdisso et al., 2024): the interviewer's prompts are dropped."""
    t = pd.read_csv(path, sep="\t")
    t.columns = [c.strip().lower() for c in t.columns]
    speaker = t["speaker"].astype(str).str.strip().str.lower()
    turns = t.loc[speaker == "participant", "value"].dropna().astype(str).str.strip()
    return [x for x in turns if x]


def load_dataset(root, splits=("train", "dev", "test")):
    """One row per participant: labels plus `turns` (list of strings) and `text` (joined).
    Uses <root>/participant_turns.csv from prepare_daic.py if present, else the raw transcripts."""
    df = pd.concat([load_split(root, s) for s in splits], ignore_index=True)
    clean = Path(root) / "participant_turns.csv"
    if clean.exists():
        t = pd.read_csv(clean).sort_values(["participant_id", "turn"])
        by_id = t.groupby("participant_id")["text"].apply(lambda s: s.astype(str).tolist()).to_dict()
    else:
        files = find_transcripts(root)
        by_id = {i: participant_turns(p) for i, p in files.items()}
    df["has_transcript"] = df["participant_id"].isin(by_id)
    df["turns"] = [by_id.get(i, []) for i in df["participant_id"]]
    df["text"] = df["turns"].apply(" ".join)
    return df
