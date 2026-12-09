"""Tests for the data part (P1): synthetic pages, manifest, split and fingerprint.

The tests build a small synthetic data set in a temporary folder, so they run
without the MERIT download and without touching data/.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from transcript_check import data, synth

SEED = 7


@pytest.fixture(scope="session")
def settings() -> data.DataSettings:
    return data.DataSettings(
        seed=SEED,
        n_merit=0,
        n_synth_transcripts=30,
        n_synth_negatives=60,
        image_long_side=400,
    )


@pytest.fixture(scope="session")
def built(tmp_path_factory, settings) -> tuple[pd.DataFrame, Path]:
    root = tmp_path_factory.mktemp("build")
    df = data.build(settings, root=root, synth_only=True)
    return df, root


# ------------------------------------------------------------- manifest shape
def test_manifest_has_agreed_columns(built):
    df, _ = built
    assert list(df.columns) == data.COLUMNS


def test_manifest_written_and_reloads(built, settings):
    df, root = built
    again = data.load_manifest(root / settings.manifest_path)
    pd.testing.assert_frame_equal(df.reset_index(drop=True), again, check_dtype=False)


def test_label_counts_match_settings(built, settings):
    df, _ = built
    assert (df["label"] == 1).sum() == settings.n_synth_transcripts
    assert (df["label"] == 0).sum() == settings.n_synth_negatives


def test_every_image_exists_and_has_the_set_size(built, settings):
    df, root = built
    for path in df["path"]:
        with Image.open(root / path) as img:
            assert img.mode == "L"
            assert max(img.size) <= settings.image_long_side


# ---------------------------------------------------------------------- split
@pytest.mark.parametrize("split", data.SPLITS)
def test_split_size_close_to_target(built, settings, split):
    df, _ = built
    share = (df["split"] == split).mean()
    assert abs(share - settings.split_fractions[split]) < 0.1


@pytest.mark.parametrize("split", data.SPLITS)
@pytest.mark.parametrize("label", [0, 1])
def test_each_split_has_both_labels(built, split, label):
    df, _ = built
    assert ((df["split"] == split) & (df["label"] == label)).any()


def test_no_document_in_two_splits(built):
    df, _ = built
    assert not df["doc_id"].duplicated().any()
    ids = [set(data.get_split(df, s)["doc_id"]) for s in data.SPLITS]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_no_group_in_two_splits(built):
    df, _ = built
    assert (df.groupby("group_id")["split"].nunique() == 1).all()


def test_split_is_repeatable_with_same_seed(built, settings):
    df, _ = built
    again = data.assign_splits(df.drop(columns="split"), settings.split_fractions, SEED)
    assert again["split"].tolist() == df["split"].tolist()


def test_split_changes_with_another_seed(built, settings):
    df, _ = built
    other = data.assign_splits(df.drop(columns="split"), settings.split_fractions, SEED + 1)
    assert other["split"].tolist() != df["split"].tolist()


def test_group_with_both_labels_is_refused():
    df = pd.DataFrame({"group_id": ["g", "g"], "label": [0, 1], "source": ["synth"] * 2})
    with pytest.raises(ValueError, match="both labels"):
        data.assign_splits(df, {"train": 0.6, "val": 0.2, "test": 0.2}, 0)


# -------------------------------------------------------------- leakage guards
def test_source_does_not_give_away_the_label(built):
    # Synthetic pages exist for both labels, so "drawn by us" is not a clue.
    df, _ = built
    assert set(df.loc[df["source"] == "synth", "label"]) == {0, 1}


def test_hard_negatives_are_present(built):
    df, _ = built
    assert set(synth.HARD_NEGATIVE_KINDS) <= set(df["kind"])


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.drop(columns="group_id"), "missing columns"),
        (lambda d: d.assign(label=2), "label must be 0 or 1"),
        (lambda d: d.assign(split="holdout"), "split must be one of"),
        (lambda d: d.assign(doc_id="same"), "unique"),
        (lambda d: d.assign(split=["train", "test"] * (len(d) // 2)), "more than one split"),
    ],
)
def test_bad_manifest_is_refused(built, change, message):
    df, _ = built
    bad = df.iloc[: len(df) // 2 * 2].copy()
    bad = bad.assign(group_id="one-group") if "more than one split" in message else bad
    with pytest.raises(ValueError, match=message):
        data.validate_manifest(change(bad))


def test_missing_manifest_gives_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m transcript_check.data"):
        data.load_manifest(tmp_path / "nope.csv")


def test_unknown_split_name_is_refused(built):
    df, _ = built
    with pytest.raises(ValueError, match="unknown split"):
        data.get_split(df, "validation")


# ---------------------------------------------------------------- fingerprint
def test_fingerprint_is_stable(built):
    df, root = built
    assert data.fingerprint(df, root) == data.fingerprint(df, root)


def test_fingerprint_matches_stored_file(built, settings):
    df, root = built
    stored = json.loads((root / settings.fingerprint_path).read_text())["fingerprint"]
    assert stored == data.fingerprint(df, root)


def test_fingerprint_changes_when_a_label_changes(built):
    df, root = built
    flipped = df.copy()
    flipped.loc[0, "label"] = 1 - flipped.loc[0, "label"]
    assert data.fingerprint(flipped, root) != data.fingerprint(df, root)


def test_rebuild_gives_same_fingerprint(tmp_path, settings, built):
    df, root = built
    again = data.build(settings, root=tmp_path, synth_only=True)
    assert data.fingerprint(again, tmp_path) == data.fingerprint(df, root)


# ---------------------------------------------------------------- synthetic
@pytest.mark.parametrize("kind", synth.ALL_KINDS)
def test_each_kind_draws_with_the_right_label(kind):
    doc = synth.make_document(kind, 0, SEED)
    assert doc.label == (1 if kind == "transcript" else 0)
    assert doc.image.size == (synth.PAGE_W, synth.PAGE_H)
    assert doc.group_id.startswith(f"synth-{kind}-")


def test_same_seed_draws_same_page():
    a = synth.make_document("transcript", 3, SEED).image
    b = synth.make_document("transcript", 3, SEED).image
    assert a.tobytes() == b.tobytes()


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown document kind"):
        synth.label_for_kind("passport")


# ------------------------------------------------------------------- settings
def test_settings_read_from_yaml_and_env(tmp_path, monkeypatch):
    cfg = tmp_path / "base.yaml"
    cfg.write_text("seed: 5\ndata:\n  n_merit: 10\n", encoding="utf-8")
    monkeypatch.setenv("TCHECK_N_MERIT", "3")
    s = data.load_settings(cfg)
    assert s.seed == 5 and s.n_merit == 3


@pytest.mark.parametrize(
    "bad",
    [
        {"split_fractions": {"train": 0.5, "val": 0.2, "test": 0.2}},
        {"split_fractions": {"train": 0.8, "test": 0.2}},
        {"n_merit": -1},
        {"hard_negative_share": 1.5},
    ],
)
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        replace(data.DataSettings(), **bad)


# ---------------------------------------------------------------------- MERIT
def test_merit_group_id_is_stable_and_tells_formats_apart():
    numeric = json.dumps({"gt_parse": {"year_9": [{"subject": "Greek", "grade": "50"}]}})
    lettered = json.dumps({"gt_parse": {"year_9": [{"subject": "Greek", "grade": "D- - 62"}]}})
    assert data.merit_group_id(numeric) == data.merit_group_id(numeric)
    assert data.merit_group_id(numeric) != data.merit_group_id(lettered)
    assert data.merit_group_id("not json") == "merit-unknown"


def test_merit_group_id_ignores_subjects():
    # Subjects change per student, so two pages from one template must match.
    a = json.dumps({"gt_parse": {"year_9": [{"subject": "Greek", "grade": "50"}]}})
    b = json.dumps({"gt_parse": {"year_9": [{"subject": "Latin", "grade": "71"}]}})
    assert data.merit_group_id(a) == data.merit_group_id(b) == "merit-number-y9"
