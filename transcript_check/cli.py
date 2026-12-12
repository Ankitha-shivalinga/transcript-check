"""One command: score every approach, choose, score the test rows once, save."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from .evaluate import (
    choose,
    guard_final,
    metrics,
    seconds_per_prediction,
    segment_table,
    summarize_seeds,
    worst_predictions,
)


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cross_source(factory, cfg, manifest: pd.DataFrame) -> float | None:
    """Fit on one kind of page only then see if real pages are still recognized.

    Fit: drawn pages in the train rows. Score: real (MERIT) pages in train + val.
    Those are all transcripts so this measures recall only. Test rows unused."""

    train = manifest[manifest["split"] == "train"]
    drawn = train[train["source"] == cfg.cross_train_source]
    real = manifest[
        manifest["split"].isin(["train", "val"]) & (manifest["source"] == cfg.cross_eval_source)
    ]
    if drawn.empty or real.empty:
        return None
    model = factory(cfg)
    model.fit(drawn)
    return round(float((model.predict_proba(real) >= cfg.threshold).mean()), 4)


def run(
    cfg,
    manifest: pd.DataFrame,
    approaches: dict,
    *,
    ocr_fn,
    open_image,
    fingerprint: str,
    log_run,
    save_version,
    reports_dir=None,
    explore: bool = False,
) -> dict:
    """approaches: {name: (factory(cfg) -> model, "baseline" or "model")}."""
    reports = Path(reports_dir or cfg.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    train = manifest[manifest["split"] == "train"]
    val = manifest[manifest["split"] == "val"]
    test = manifest[manifest["split"] == "test"]
    seeds = [cfg.seed + i for i in range(cfg.n_seeds)]

    rows, fitted, val_scores = [], {}, {}
    for name, (factory, kind) in approaches.items():
        print(f"== {name}", flush=True)
        per_seed = []
        for seed in seeds:
            seeded = replace(cfg, seed=seed)
            model = factory(seeded)
            model.fit(train)
            proba = model.predict_proba(val)
            scores = metrics(val["label"], proba, cfg.threshold)
            per_seed.append(scores)
            log_run(
                {"model": name, "seed": seed, "settings": asdict(cfg)},
                {
                    "val_f1": scores["f1"],
                    "val_recall": scores["recall"],
                    "val_precision": scores["precision"],
                    "val_accuracy": scores["accuracy"],
                },
                fingerprint,
            )
            if seed == cfg.seed:
                fitted[name], val_scores[name] = model, proba
        summary = summarize_seeds(per_seed)
        rows.append(
            {
                "approach": name,
                "kind": kind,
                "f1_mean": summary["f1"]["mean"],
                "f1_min": summary["f1"]["min"],
                "f1_max": summary["f1"]["max"],
                "recall_mean": summary["recall"]["mean"],
                "recall_min": summary["recall"]["min"],
                "recall_max": summary["recall"]["max"],
                "precision_mean": summary["precision"]["mean"],
                "accuracy_mean": summary["accuracy"]["mean"],
                "cross_source_recall": cross_source(factory, cfg, manifest),
                "seconds_per_prediction": seconds_per_prediction(
                    fitted[name], val, ocr_fn, open_image
                ),
            }
        )

    decision = choose(rows, cfg.tie_margin, cfg.max_predict_seconds, cfg.cross_min_precision)
    chosen = decision["approach"]
    final_path = reports / "final.json"
    if not explore:
        existing = json.loads(final_path.read_text()) if final_path.exists() else None
        guard_final(existing, chosen)

    for row in rows:
        row["tied"] = row["approach"] in decision["tied"]
        row["chosen"] = row["approach"] == chosen
    pd.DataFrame(rows).to_csv(reports / "results.csv", index=False)

    # Error analysis on VALIDATION rows only
    worst_predictions(val, val_scores[chosen]).to_csv(reports / "errors_val.csv", index=False)
    segment_table(val, val_scores[chosen], cfg.threshold).to_csv(
        reports / "segments_val.csv", index=False
    )

    if explore:  # validation only: no test scores, no final.json, no new version
        print(f"explore: best is {chosen} ({decision['why']}). Test rows untouched.")
        return {"chosen": chosen, "tied": decision["tied"], "validation": rows}

    # The test rows: once for the chosen model only
    test_scores = metrics(test["label"], fitted[chosen].predict_proba(test), cfg.threshold)
    baseline_test = {
        n: metrics(test["label"], fitted[n].predict_proba(test), cfg.threshold)
        for n, (_, kind) in approaches.items()
        if kind == "baseline"
    }
    chosen_row = next(r for r in rows if r["chosen"])
    metadata = {
        "approach": chosen,
        "backbone": getattr(fitted[chosen], "backbone_name", None),
        "settings": asdict(cfg),
        "fingerprint": fingerprint,
        "metrics": {"validation": chosen_row, "test": test_scores},
        "baselines": {
            "validation": [r for r in rows if r["kind"] == "baseline"],
            "test": baseline_test,
        },
        "tied": decision["tied"],
        "git_commit": git_commit(),
    }
    version = save_version(fitted[chosen], metadata, cfg)

    final = {
        "chosen": chosen,
        "version": version,
        "rule": decision["why"],
        "tied": decision["tied"],
        "seeds": seeds,
        "fingerprint": fingerprint,
        "validation": {r["approach"]: r for r in rows},
        "test": test_scores,
        "test_baselines": baseline_test,
    }
    final_path.write_text(json.dumps(final, indent=2, sort_keys=True))
    print(f"chosen: {chosen} ({decision['why']}); saved {version}")
    return final


def main(argv=None) -> None:
    import argparse

    from PIL import Image

    parser = argparse.ArgumentParser(prog="transcript_check.cli")
    parser.add_argument(
        "--explore",
        action="store_true",
        help="validation rows only: no test scores, no final.json, no new version",
    )
    args = parser.parse_args(argv)

    # WIRING: these names come from teammates' files (checked against the repo)
    from . import ocr  # P2 add_text(df, cache_path, lang), extract_text(image)
    from .baselines import KeywordBaseline, MajorityBaseline  # P2
    from .classical import ClassicalModel  # P2
    from .config import load_config  # P2
    from .data import fingerprint, load_manifest  # P1
    from .hf_image import HFImageModel  # P3
    from .hf_text import HFTextModel  # P3
    from .tracking import RunLog  # P2

    if args.explore:
        save_version = None  # explore never saves a version
    else:
        from .registry import save_version  # P4

    cfg = load_config()
    manifest = load_manifest()
    manifest = ocr.add_text(manifest, cfg.ocr_cache, cfg.ocr_lang)

    approaches = {
        "majority": (lambda c: MajorityBaseline(), "baseline"),
        "keyword_rule": (lambda c: KeywordBaseline(), "baseline"),
        "classical_tfidf": (
            lambda c: ClassicalModel(c.max_features, c.C, c.max_iter, c.seed),
            "model",
        ),
        "hf_image_dit": (
            lambda c: HFImageModel(cfg.hf_image_model, cfg.embed_cache, cfg.head_C, c.seed),
            "model",
        ),
        "hf_text_minilm": (
            lambda c: HFTextModel(
                cfg.hf_text_model,
                cfg.embed_cache,
                cfg.head_C,
                c.seed,
                cfg.hf_text_max_len,
            ),
            "model",
        ),
    }
    run(
        cfg,
        manifest,
        approaches,
        ocr_fn=lambda image: ocr.extract_text(image),
        open_image=lambda path: Image.open(path).convert("RGB"),
        fingerprint=fingerprint(manifest),
        log_run=RunLog(cfg.tracking_dir).record,
        save_version=save_version,
        explore=args.explore,
    )


if __name__ == "__main__":
    main()
