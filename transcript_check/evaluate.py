"""Scoring, choosing, timing and error analysis. Nothing here fits a model."""

from __future__ import annotations

import statistics
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

MEASURES = ("f1", "recall", "precision", "accuracy")


def metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Scores for the transcript class (label 1) at the warning threshold."""
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {
        "f1": f1,
        "recall": recall,
        "precision": precision,
        "accuracy": float((pred == y).mean()),
        "false_alarms": fp,
        "missed": fn,
    }
    if 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, proba))
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def mean_range(values: list[float]) -> dict:
    return {
        "mean": round(statistics.mean(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def summarize_seeds(per_seed: list[dict]) -> dict:
    """Mean and range over seeds for each measure."""
    return {m: mean_range([run[m] for run in per_seed]) for m in MEASURES}


def tied_candidates(rows: list[dict], margin: float, by: str = "f1_mean") -> list[str]:
    """Names whose score is within `margin` of the best one."""
    if not rows:
        return []
    best = max(r[by] for r in rows)
    return [r["approach"] for r in rows if r[by] >= best - margin]


def choose(
    rows: list[dict],
    margin: float,
    max_seconds: float,
    min_precision: float = 0.80,
) -> dict:
    """The rule, written down before scoring:

    1. Only real models can ship (not baselines), and only if one prediction takes less than
    max_seconds.
    2. Top = best mean validation F1. Anything within `margin` of it is tied.
    3. Among tied: highest cross-source recall but a model's cross-source recall only counts if its
    validation precision is at least `min_precision` (a model that say "transcript" for everything
    would otherwise look perfect. Then the fastest.)"""

    eligible = [r for r in rows if r["kind"] == "model"]
    fast = [r for r in eligible if r["seconds_per_prediction"] < max_seconds]
    if not fast:
        raise ValueError("No model predicts in under the time limit.")
    tied = tied_candidates(fast, margin)
    pool = [r for r in fast if r["approach"] in tied]

    def order(r):
        cross = r.get("cross_source_recall")
        precise = (r.get("precision_mean") or 0.0) >= min_precision
        credit = cross if (cross is not None and precise) else -1.0
        return (-credit, r["seconds_per_prediction"])

    winner = sorted(pool, key=order)[0]
    why = "highest validation F1"
    if len(tied) > 1:
        why = (
            f"tied within {margin} of the best F1 with {sorted(tied)}; "
            f"broken by cross-source recall (counted only at validation) "
            f"precision >= {min_precision}), then speed"
        )
    return {"approach": winner["approach"], "tied": tied, "why": why}


def worst_predictions(df: pd.DataFrame, proba, n: int = 10) -> pd.DataFrame:
    """The n rows where the score is furthest from the true label."""
    out = df.copy()
    out["score"] = np.asarray(proba)
    out["error"] = (out["label"] - out["score"]).abs()
    keep = [c for c in ("doc_id", "source", "kind", "group_id") if c in out.columns]
    cols = [*keep, "label", "score", "error"]
    return out.sort_values("error", ascending=False).head(n)[cols].reset_index(drop=True)


def segment_table(
    df: pd.DataFrame, proba, threshold: float, by: tuple[str, ...] = ("source", "kind")
) -> pd.DataFrame:
    """Where does it fail? One row per segment, worst first."""
    out = df.copy()
    out["score"] = np.asarray(proba)
    out["wrong"] = ((out["score"] >= threshold).astype(int) != out["label"]).astype(int)
    keys = [c for c in by if c in out.columns]
    table = (
        out.groupby(keys)
        .agg(n=("wrong", "size"), wrong=("wrong", "sum"), mean_score=("score", "mean"))
        .reset_index()
    )
    table["error_rate"] = (table["wrong"] / table["n"]).round(4)
    table["mean_score"] = table["mean_score"].round(4)
    return table.sort_values(["error_rate", "n"], ascending=False).reset_index(drop=True)


def seconds_per_prediction(model, frame: pd.DataFrame, ocr_fn, open_image, n=5) -> float:
    """Median time to answer ONE upload as the app would, including OCR if used."""
    rows = frame.head(n)
    times = []
    for number, (_, row) in enumerate(rows.iterrows()):
        image = open_image(row["path"])
        started = time.perf_counter()
        text = ocr_fn(image) if getattr(model, "uses_text", True) else ""
        one = pd.DataFrame({"image": [image], "text": [text]})
        model.predict_proba(one)
        elapsed = time.perf_counter() - started
        if number > 0:  # the first call loads the backbone: not what a user waits for
            times.append(elapsed)
    return round(statistics.median(times or [elapsed]), 3)


def guard_final(existing: dict | None, chosen: str) -> None:
    """The test rows may be scored for ONE choice. A different choice is refused."""
    if existing and existing.get("chosen") != chosen:
        raise SystemExit(
            f"final.json already holds test scores for '{existing.get('chosen')}'. "
            f"The test rows are used once so they cannot be used again for '{chosen}'."
        )
