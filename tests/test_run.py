"""One full pass of the training command with tiny models and a stand-in rule."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from transcript_check.baselines import MajorityBaseline as Majority
from transcript_check.cli import cross_source, run
from transcript_check.hf_image import HFImageModel
from transcript_check.hf_text import HFTextModel


class WordRule:
    """Stands in for the classical model: reads the text column."""

    uses_text = True

    def fit(self, frame):
        pass

    def predict_proba(self, frame):
        return frame["text"].str.contains("transcript").astype(float).to_numpy()


def with_text(frame):
    out = frame.copy()
    out["text"] = [
        "official transcript credits grade" if y else "dear school letter" for y in out["label"]
    ]
    return out


@pytest.fixture()
def approaches(p3_cfg):
    return {
        "majority": (lambda c: Majority(), "baseline"),
        "word_rule": (lambda c: WordRule(), "model"),
        "image": (
            lambda c: HFImageModel(p3_cfg.hf_image_model, p3_cfg.embed_cache, 1.0, c.seed),
            "model",
        ),
        "text": (
            lambda c: HFTextModel(p3_cfg.hf_text_model, p3_cfg.embed_cache, 1.0, c.seed, 16),
            "model",
        ),
    }


def go(cfg, manifest, approaches, logged, saved=None, explore=False):
    def fake_save(model, metadata, config):
        (saved if saved is not None else []).append(metadata)
        return "v0001"

    return run(
        cfg,
        with_text(manifest),
        approaches,
        ocr_fn=lambda image: "official transcript credits grade",
        open_image=lambda path: Image.open(path).convert("RGB"),
        fingerprint="abc123",
        log_run=lambda params, metrics, fp: logged.append((params, metrics, fp)),
        save_version=fake_save,
        explore=explore,
    )


def test_full_run_writes_every_report_file(p3_cfg, p3_manifest, approaches):
    logged, saved = [], []
    final = go(p3_cfg, p3_manifest, approaches, logged, saved)
    reports = Path(p3_cfg.reports_dir)
    for name in ("results.csv", "final.json", "errors_val.csv", "segments_val.csv"):
        assert (reports / name).exists()
    table = pd.read_csv(reports / "results.csv")
    assert set(table["approach"]) == set(approaches)
    assert table["chosen"].sum() == 1
    assert len(logged) == len(approaches) * p3_cfg.n_seeds
    assert final["version"] == "v0001" and final["fingerprint"] == "abc123"
    assert "majority" in final["test_baselines"]
    meta = saved[0]
    assert {"settings", "fingerprint", "metrics", "baselines"} <= set(meta)
    assert meta["metrics"]["test"] == final["test"]


def test_the_saved_scores_belong_to_the_chosen_model(p3_cfg, p3_manifest, approaches):
    final = go(p3_cfg, p3_manifest, approaches, [])
    on_disk = json.loads((Path(p3_cfg.reports_dir) / "final.json").read_text())
    assert on_disk["chosen"] == final["chosen"]
    assert set(on_disk["test"]) >= {"f1", "recall", "precision", "accuracy"}


def test_a_second_run_with_a_different_winner_is_refused(p3_cfg, p3_manifest, approaches):
    go(p3_cfg, p3_manifest, approaches, [])
    path = Path(p3_cfg.reports_dir) / "final.json"
    on_disk = json.loads(path.read_text())
    on_disk["chosen"] = "someone_else"
    path.write_text(json.dumps(on_disk))
    with pytest.raises(SystemExit, match="used once"):
        go(p3_cfg, p3_manifest, approaches, [])


def test_explore_mode_never_touches_the_test_rows(p3_cfg, p3_manifest, approaches):
    seen = []

    class Spy(WordRule):
        def predict_proba(self, frame):
            if "split" in frame:  # the one-row timing calls have no split column
                seen.extend(frame["split"])
            return super().predict_proba(frame)

    approaches["spy"] = (lambda c: Spy(), "model")
    saved = []
    go(p3_cfg, p3_manifest, approaches, [], saved, explore=True)
    assert "test" not in set(seen)
    assert saved == []  # no version saved
    assert not (Path(p3_cfg.reports_dir) / "final.json").exists()
    assert (Path(p3_cfg.reports_dir) / "results.csv").exists()


def test_cross_source_fits_on_drawn_pages_and_scores_real_pages(p3_cfg, p3_manifest):
    called = {}

    class Spy(WordRule):
        def fit(self, frame):
            called["sources"] = set(frame["source"])

        def predict_proba(self, frame):
            called["scored"] = frame
            return np.ones(len(frame))

    recall = cross_source(lambda c: Spy(), p3_cfg, with_text(p3_manifest))
    assert called["sources"] == {"synth"}
    assert set(called["scored"]["source"]) == {"merit"}
    assert set(called["scored"]["split"]) <= {"train", "val"}
    assert recall == 1.0


def test_cross_source_skips_when_there_are_no_real_pages(p3_cfg, p3_manifest):
    only_drawn = p3_manifest[p3_manifest["source"] == "synth"]
    assert cross_source(lambda c: WordRule(), p3_cfg, with_text(only_drawn)) is None
