"""Run records and one-shot locks (code finding F, decision 25).

- write_record(out, name, ...) writes <out>/<name>_run_record.json next to the results: date, command line,
  settings, library versions, code version (git commit), and the counts and chosen settings the run reports.
  Numbers and settings only, never text or ids.
- The test set and eRisk are scored once. check_lock(name) stops a script if locks/<name>.lock exists, and
  write_lock(name, record) creates it after a successful run. The locks folder is committed, so the one-shot
  runs leave a visible trace in the repository. Deleting a lock is a deliberate act.
"""
import datetime as dt
import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path

LOCKS = Path(__file__).resolve().parent / "locks"
LIBRARIES = ["numpy", "pandas", "sklearn", "imblearn", "sentence_transformers", "torch", "transformers"]


def library_versions():
    out = {"python": platform.python_version()}
    for lib in LIBRARIES:
        try:
            out[lib] = importlib.import_module(lib).__version__
        except Exception:  # not installed, or import error: record that instead of failing
            out[lib] = None
    return out


def git_commit():
    try:
        here = Path(__file__).resolve().parent
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True)
        if rev.returncode != 0:
            return None
        return rev.stdout.strip() + (" (uncommitted changes)" if dirty.stdout.strip() else "")
    except OSError:
        return None


def make_record(args, **extra):
    """args: the argparse Namespace. extra: counts, chosen settings, anything numeric."""
    return {"run_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv), "settings": vars(args), "code_commit": git_commit(),
            "libraries": library_versions(), **extra}


def write_record(out, name, record):
    out = Path(out)
    out.mkdir(exist_ok=True)
    path = out / f"{name}_run_record.json"
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return path


def check_lock(name):
    lock = LOCKS / f"{name}.lock"
    if lock.exists():
        raise SystemExit(f"{name} has already been scored once (see {lock}). This run is one-shot by design; "
                         "the lock is not removed by the code.")


def write_lock(name, record):
    LOCKS.mkdir(exist_ok=True)
    lock = LOCKS / f"{name}.lock"
    lock.write_text(json.dumps({k: record.get(k) for k in ("run_at", "command", "code_commit")}, indent=2),
                    encoding="utf-8")
    return lock
