r"""Step 0: turn the DAIC-WOZ download into one small, clean file. Runs locally only.

Reads the session zips directly (no need to unzip them), takes only *_TRANSCRIPT.csv from each,
keeps the participant's turns, and writes:
    <out>/participant_turns.csv   participant_id, turn, start_time, stop_time, text
    <out>/<the three split files>  copied unchanged (labels)
    <out>/prep_report.txt          counts only

    python prepare_daic.py --download PATH_TO_DAIC_WOZ_DOWNLOAD --out PATH_TO_DAIC_CLEAN

Text is kept exactly as transcribed (no lower-casing, no removing words). Cleaning choices
belong in the model pipeline, where they can be compared and reversed.
"""
import argparse
import io
import re
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from daic_io import SPLIT_FILES

# Real transcripts only: skips macOS "._300_TRANSCRIPT.csv" copies and __MACOSX folders.
TRANSCRIPT = re.compile(r"^(\d+)_TRANSCRIPT\.csv$")


def transcript_id(name):
    if "__MACOSX" in Path(name).parts:
        return None
    m = TRANSCRIPT.match(Path(name).name)
    return int(m.group(1)) if m else None


def read_transcript(raw_bytes):
    t = pd.read_csv(io.BytesIO(raw_bytes), sep="\t")
    t.columns = [c.strip().lower() for c in t.columns]
    return t


def participant_rows(pid, t):
    speaker = t["speaker"].astype(str).str.strip().str.lower()
    p = t[speaker == "participant"].copy()
    p["text"] = p["value"].astype(str).str.strip()
    p = p[p["text"].ne("") & p["value"].notna()]
    return pd.DataFrame({"participant_id": pid, "turn": range(1, len(p) + 1),
                         "start_time": p["start_time"].values, "stop_time": p["stop_time"].values,
                         "text": p["text"].values})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", required=True, help="folder with the DAIC-WOZ zips and split CSVs")
    ap.add_argument("--out", required=True, help="new folder for the clean data")
    args = ap.parse_args()
    src, out = Path(args.download), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    frames, problems = [], []
    seen = set()

    def add(name, raw):
        pid = transcript_id(name)
        if pid is None or pid in seen:
            return
        try:
            frames.append(participant_rows(pid, read_transcript(raw)))
            seen.add(pid)
        except Exception as e:  # report and carry on; one bad file shouldn't stop the run
            problems.append(f"{pid}: {type(e).__name__}: {e}")

    for zpath in sorted(src.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zpath) as z:
                for name in z.namelist():
                    if transcript_id(name) is not None:
                        add(name, z.read(name))
                    elif ("__MACOSX" not in Path(name).parts and Path(name).name in SPLIT_FILES.values()
                          and not (out / Path(name).name).exists()):
                        (out / Path(name).name).write_bytes(z.read(name))
        except zipfile.BadZipFile:
            problems.append(f"{zpath.name}: not a valid zip")
    for f in sorted(src.rglob("*_TRANSCRIPT.csv")):  # transcripts that are already unzipped
        add(f.name, f.read_bytes())
    for fname in SPLIT_FILES.values():
        hits = [h for h in src.rglob(fname) if "__MACOSX" not in h.parts]
        if hits and not (out / fname).exists():
            shutil.copy(hits[0], out / fname)

    turns = pd.concat(frames, ignore_index=True).sort_values(["participant_id", "turn"])
    turns.to_csv(out / "participant_turns.csv", index=False)

    labelled = set()
    for fname in SPLIT_FILES.values():
        if (out / fname).exists():
            labelled |= set(pd.read_csv(out / fname).iloc[:, 0].astype(int))
    words = turns.groupby("participant_id")["text"].apply(lambda s: s.str.split().str.len().sum())
    report = [
        f"Transcripts read: {len(seen)}",
        f"Participant turns kept: {len(turns)}",
        f"Words per participant: mean {words.mean():.0f}, min {words.min()}, max {words.max()}",
        f"Split files found: {[f for f in SPLIT_FILES.values() if (out / f).exists()]}",
        f"Labelled participants without a transcript: {sorted(labelled - seen)}",
        f"Transcripts without a label: {len(seen - labelled)} (expected for some sessions)",
        f"Problems: {problems or 'none'}",
    ]
    (out / "prep_report.txt").write_text("\n".join(report))
    print("\n".join(report))
    print(f"\nClean data in {out}. Check the report before deleting anything.")


if __name__ == "__main__":
    main()
