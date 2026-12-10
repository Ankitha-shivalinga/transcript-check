"""Experiment tracking: one JSON line per run in runs/runs.jsonl.

Every run records its settings, its scores, the data fingerprint and the Git
commit, so any number in the report can be traced back to how it was made.
"""

import json
import subprocess
import time
import uuid
from pathlib import Path


def git_commit():
    """The current commit, or 'unknown' outside a Git repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class RunLog:
    """Append one JSON line per run to runs.jsonl. No libraries, easy to read."""

    def __init__(self, folder="runs"):
        self.path = Path(folder) / "runs.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, params, metrics, fingerprint="", note=""):
        """Add one run and return its id. Never changes earlier runs."""
        entry = {
            "run_id": uuid.uuid4().hex[:8],
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": git_commit(),
            "fingerprint": fingerprint,
            "params": params,
            "metrics": metrics,
            "note": note,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry["run_id"]

    def runs(self):
        """Every run recorded so far, oldest first."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def best(self, metric="val_f1", model=None):
        """The run with the highest score, optionally for one model only."""
        runs = self.runs()
        if model is not None:
            runs = [r for r in runs if r["params"].get("model") == model]
        return max(runs, key=lambda r: r["metrics"][metric]) if runs else None
