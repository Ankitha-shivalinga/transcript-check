import json
import subprocess

import pytest

from transcript_check import tracking
from transcript_check.tracking import RunLog


def test_record_writes_one_line_with_everything(tmp_path):
    log = RunLog(tmp_path)
    run_id = log.record({"model": "keyword", "seed": 42}, {"val_f1": 0.7}, "abc123")
    lines = (tmp_path / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["run_id"] == run_id
    assert entry["fingerprint"] == "abc123"
    assert entry["params"]["model"] == "keyword"
    assert entry["metrics"]["val_f1"] == 0.7
    assert entry["git_commit"]


def test_new_runs_are_added_not_overwritten(tmp_path):
    log = RunLog(tmp_path)
    first = log.record({"model": "majority"}, {"val_f1": 0.0})
    second = log.record({"model": "keyword"}, {"val_f1": 0.7})
    assert [r["run_id"] for r in log.runs()] == [first, second]


def test_no_file_means_no_runs(tmp_path):
    log = RunLog(tmp_path / "empty")
    assert log.runs() == []
    assert log.best() is None


@pytest.fixture
def three_runs(tmp_path):
    log = RunLog(tmp_path)
    log.record({"model": "keyword"}, {"val_f1": 0.70, "val_recall": 0.95}, note="a")
    log.record({"model": "classical"}, {"val_f1": 0.90, "val_recall": 0.85}, note="b")
    log.record({"model": "classical"}, {"val_f1": 0.80, "val_recall": 0.90}, note="c")
    return log


@pytest.mark.parametrize(
    ("metric", "model", "expected_note"),
    [
        ("val_f1", None, "b"),
        ("val_recall", None, "a"),
        ("val_recall", "classical", "c"),
        ("val_f1", "keyword", "a"),
    ],
)
def test_best_picks_the_highest_score(three_runs, metric, model, expected_note):
    assert three_runs.best(metric, model)["note"] == expected_note


def test_best_for_a_model_with_no_runs_is_none(three_runs):
    assert three_runs.best(model="hf_image") is None


def test_git_commit_outside_a_repo_is_unknown(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("git is not installed")

    monkeypatch.setattr(subprocess, "run", fail)
    assert tracking.git_commit() == "unknown"
