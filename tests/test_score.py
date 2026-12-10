import pandas as pd
import pytest

from transcript_check import score
from transcript_check.baselines import KeywordBaseline
from transcript_check.classical import ClassicalModel
from transcript_check.config import load_config

VAL = pd.DataFrame(
    {
        "label": [1, 1, 0, 0, 0],
        "kind": ["transcript", "transcript", "school_letter", "course_registration", "invoice"],
        "source": ["merit", "synth", "synth", "synth", "synth"],
    }
)


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        (0.5, {"precision": 2 / 3, "recall": 1.0}),  # one false alarm at 0.6
        (0.7, {"precision": 1.0, "recall": 1.0}),
        (0.85, {"precision": 1.0, "recall": 0.5}),  # misses the 0.8 transcript
    ],
)
def test_metrics_change_with_the_threshold(threshold, expected):
    result = score.metrics([1, 1, 0, 0, 0], [0.9, 0.8, 0.6, 0.2, 0.1], threshold)
    assert result["precision"] == pytest.approx(expected["precision"])
    assert result["recall"] == pytest.approx(expected["recall"])


def test_no_transcript_found_gives_zero_not_an_error():
    result = score.metrics([1, 0], [0.0, 0.0], 0.5)
    assert result == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_segments_pick_the_right_rows():
    parts = score.segments(VAL)
    assert list(parts["all"]) == [True, True, True, True, True]
    assert list(parts["hard"]) == [True, True, True, True, False]
    assert list(parts["easy"]) == [True, True, False, False, True]
    assert list(parts["merit"]) == [True, False, False, False, False]
    assert list(parts["synth"]) == [False, True, True, True, True]


def test_score_by_segment_names_every_metric():
    result = score.score_by_segment(VAL, [0.9, 0.8, 0.6, 0.2, 0.1], 0.5)
    for key in ("val_f1", "val_recall", "val_hard_f1", "val_easy_f1", "val_merit_recall"):
        assert key in result
    assert result["val_easy_precision"] == 1.0  # the false alarm is a hard negative
    assert result["val_hard_precision"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("keyword", KeywordBaseline),
        ("classical", ClassicalModel),
    ],
)
def test_build_model_gives_the_named_model(name, kind):
    cfg = load_config(path=None, environ={})
    assert isinstance(score.build_model(name, cfg, seed=1), kind)


def test_build_model_refuses_an_unknown_name():
    cfg = load_config(path=None, environ={})
    with pytest.raises(ValueError, match="unknown P2 model"):
        score.build_model("hf_image", cfg, seed=1)


def test_cross_source_trains_on_synth_and_never_touches_test():
    df = pd.DataFrame(
        {
            "doc_id": ["a", "b", "c", "d", "e", "f"],
            "split": ["train", "train", "train", "val", "val", "test"],
            "source": ["synth", "synth", "merit", "merit", "synth", "merit"],
        }
    )
    synth_train, merit_rows, synth_val = score.cross_source_rows(df)
    assert list(synth_train["doc_id"]) == ["a", "b"]  # synth rows of the train split
    assert list(merit_rows["doc_id"]) == ["c", "d"]  # MERIT rows of train and val
    assert list(synth_val["doc_id"]) == ["e"]  # synth rows of the val split
    assert "f" not in set(merit_rows["doc_id"]) | set(synth_val["doc_id"])  # never test
