"""Score the P2 models on the validation rows and log every run.

Run from the repository root, after building the data and the OCR text:

    python -m transcript_check.score                       # all three P2 models
    python -m transcript_check.score --models keyword      # just one

Each model is trained on the training rows and scored on the validation rows,
once per seed (seed, seed + 1, ...). Every run goes to runs/runs.jsonl, and a
table of all runs goes to reports/p2_val_results.csv.

Scores are reported for all validation rows and for parts of them:
    hard   transcripts + hard negatives (letters, registrations, verifications, fees)
    easy   transcripts + easy negatives (resumes, cover letters, invoices)
    merit  MERIT pages only
    synth  pages we drew only
`kind` and `source` are used only to pick these parts, never as model inputs.
The test rows are not used here.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from transcript_check.baselines import KeywordBaseline, MajorityBaseline
from transcript_check.classical import ClassicalModel
from transcript_check.config import load_config
from transcript_check.data import fingerprint, get_split, load_manifest, load_settings
from transcript_check.ocr import add_text
from transcript_check.synth import EASY_NEGATIVE_KINDS, HARD_NEGATIVE_KINDS
from transcript_check.tracking import RunLog

P2_MODELS = ("majority", "keyword", "classical")


def build_model(name, cfg, seed):
    """A new, untrained model of the given kind."""
    if name == "majority":
        return MajorityBaseline()
    if name == "keyword":
        return KeywordBaseline()
    if name == "classical":
        return ClassicalModel(cfg.max_features, cfg.C, cfg.max_iter, seed)
    raise ValueError(f"unknown P2 model {name!r}; choose from {P2_MODELS}")


def metrics(labels, scores, threshold):
    """Precision, recall and F1 for the transcript class."""
    predicted = (np.asarray(scores) >= threshold).astype(int)
    return {
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
    }


def segments(df):
    """Which rows belong to each part we report, as True/False columns."""
    transcript = df["label"] == 1
    return {
        "all": pd.Series(True, index=df.index),
        "hard": transcript | df["kind"].isin(HARD_NEGATIVE_KINDS),
        "easy": transcript | df["kind"].isin(EASY_NEGATIVE_KINDS),
        "merit": df["source"] == "merit",
        "synth": df["source"] == "synth",
    }


def score_by_segment(df, scores, threshold):
    """One flat dict, for example val_f1, val_recall, val_hard_f1, val_merit_recall."""
    scores = np.asarray(scores)
    result = {}
    for part, rows in segments(df).items():
        prefix = "val_" if part == "all" else f"val_{part}_"
        labels = df.loc[rows, "label"]
        part_scores = scores[rows.to_numpy()]
        for name, value in metrics(labels, part_scores, threshold).items():
            result[prefix + name] = value
    return result


def run(cfg, df, models=P2_MODELS, log=None):
    """Train and score each model once per seed. Returns one row per run."""
    train, val = get_split(df, "train"), get_split(df, "val")
    data_id = fingerprint(df)
    rows = []
    for name in models:
        for i in range(cfg.n_seeds):
            seed = cfg.seed + i
            model = build_model(name, cfg, seed).fit(train)
            result = score_by_segment(val, model.predict_proba(val), cfg.threshold)
            if log is not None:
                params = {**cfg.as_dict(), "model": name, "model_seed": seed}
                log.record(params, result, data_id)
            rows.append({"model": name, "seed": seed, **result})
            if name == "classical" and i == 0:
                towards, away = model.top_words(10)
                print(f"classical, words towards transcript: {towards}")
                print(f"classical, words towards not:        {away}")
    return pd.DataFrame(rows)


def cross_source_rows(df):
    """The rows for the cross-source check: (train on, score MERIT, score synth).

    Train on drawn pages in the train split. Score MERIT pages in the train and
    val splits, and drawn pages in the val split. Never the test rows.
    """
    synth_train = df[(df["split"] == "train") & (df["source"] == "synth")]
    merit_rows = df[(df["split"] != "test") & (df["source"] == "merit")]
    synth_val = df[(df["split"] == "val") & (df["source"] == "synth")]
    return synth_train, merit_rows, synth_val


def run_cross_source(cfg, df, models=P2_MODELS, log=None):
    """Train on our drawn pages only, then count how many MERIT transcripts are found.

    Training rows: the train split, drawn (synth) pages only.
    Scored rows:   MERIT pages in the train and val splits. They are all
                   transcripts, so only recall can be measured. The model has
                   never seen a MERIT page, so train rows are fair to score here.
                   For comparison, also the drawn pages in the val split.
    The split is not changed and the test rows are not used.
    """
    synth_train, merit_rows, synth_val = cross_source_rows(df)
    data_id = fingerprint(df)
    rows = []
    for name in models:
        for i in range(cfg.n_seeds):
            seed = cfg.seed + i
            model = build_model(name, cfg, seed).fit(synth_train)
            merit = metrics(merit_rows["label"], model.predict_proba(merit_rows), cfg.threshold)
            synth = metrics(synth_val["label"], model.predict_proba(synth_val), cfg.threshold)
            result = {
                "merit_recall": merit["recall"],
                "synth_val_f1": synth["f1"],
                "synth_val_recall": synth["recall"],
                "synth_val_precision": synth["precision"],
            }
            if log is not None:
                params = {**cfg.as_dict(), "model": name, "model_seed": seed}
                log.record(params, result, data_id, note="train on synth, score on merit")
            rows.append({"model": name, "seed": seed, **result})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score the P2 models on the validation rows.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--models", nargs="+", default=list(P2_MODELS), choices=P2_MODELS)
    parser.add_argument(
        "--cross-source", action="store_true", help="train on synth only, score on MERIT"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    df = load_manifest(load_settings(args.config).manifest_path)
    df = add_text(df, cfg.ocr_cache, cfg.ocr_lang)

    if args.cross_source:
        table = run_cross_source(cfg, df, args.models, RunLog(cfg.tracking_dir))
        out = Path(cfg.reports_dir) / "p2_cross_source.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.round(4).to_csv(out, index=False)
        columns = ["merit_recall", "synth_val_f1"]
        summary = table.groupby("model", sort=False)[columns].agg(["mean", "min", "max"])
        print(summary.round(3).to_string())
        print(f"\n{len(table)} runs logged to {cfg.tracking_dir}/runs.jsonl, table in {out}")
        return

    table = run(cfg, df, args.models, RunLog(cfg.tracking_dir))
    out = Path(cfg.reports_dir) / "p2_val_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out, index=False)

    columns = ["val_f1", "val_recall", "val_precision", "val_hard_f1", "val_merit_recall"]
    summary = table.groupby("model", sort=False)[columns].agg(["mean", "min", "max"])
    print(summary.round(3).to_string())
    print(f"\n{len(table)} runs logged to {cfg.tracking_dir}/runs.jsonl, table in {out}")


if __name__ == "__main__":
    main()
