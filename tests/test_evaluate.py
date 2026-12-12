import pandas as pd
import pytest

from transcript_check.evaluate import (
    choose,
    guard_final,
    mean_range,
    metrics,
    segment_table,
    summarize_seeds,
    tied_candidates,
    worst_predictions,
)


@pytest.mark.parametrize(
    ("y", "proba", "expected"),
    [
        (
            [1, 1, 0, 0],
            [0.9, 0.8, 0.1, 0.2],
            {"f1": 1.0, "recall": 1.0, "precision": 1.0},
        ),
        (
            [1, 1, 0, 0],
            [0.9, 0.2, 0.7, 0.1],
            {"f1": 0.5, "recall": 0.5, "precision": 0.5},
        ),
        (
            [1, 1, 0, 0],
            [0.1, 0.2, 0.3, 0.4],
            {"f1": 0.0, "recall": 0.0, "precision": 0.0},
        ),
        (
            [1, 1, 0, 0],
            [0.1, 0.2, 0.3, 0.4],
            {"f1": 0.0, "recall": 0.0, "precision": 0.0},
        ),
        (
            [1, 0, 0, 0],
            [0.9, 0.9, 0.9, 0.1],
            {"f1": 0.5, "recall": 1.0, "precision": 1 / 3},
        ),
    ],
)
def test_metrics_on_hand_worked_examples(y, proba, expected):
    scores = metrics(y, proba, threshold=0.5)
    for name, value in expected.items():
        assert scores[name] == pytest.approx(value, abs=1e-3)


def test_always_no_scores_zero_f1_but_high_accuracy():
    scores = metrics([1, 0, 0, 0], [0, 0, 0, 0])
    assert scores["f1"] == 0.0 and scores["accuracy"] == 0.75


def test_mean_and_range_over_seeds():
    runs = [{m: v for m in ("f1", "recall", "precision", "accuracy")} for v in (0.8, 0.9, 1.0)]
    summary = summarize_seeds(runs)
    assert summary["f1"] == {"mean": 0.9, "min": 0.8, "max": 1.0}
    assert mean_range([0.5, 0.5]) == {"mean": 0.5, "min": 0.5, "max": 0.5}


@pytest.mark.parametrize(
    ("margin", "expected"),
    [(0.0, ["a"]), (0.02, ["a", "b"]), (0.5, ["a", "b", "c"])],
)
def test_tied_candidates_follow_the_margin(margin, expected):
    rows = [
        {"approach": "a", "f1_mean": 0.95},
        {"approach": "b", "f1_mean": 0.94},
        {"approach": "c", "f1_mean": 0.60},
    ]
    assert tied_candidates(rows, margin) == expected


def row(name, f1, cross, seconds, kind="model", precision=1.0):
    return {
        "approach": name,
        "kind": kind,
        "f1_mean": f1,
        "precision_mean": precision,
        "cross_source_recall": cross,
        "seconds_per_prediction": seconds,
    }


def test_baselines_never_win():
    rows = [row("rule", 0.99, 1.0, 0.1, "baseline"), row("m", 0.80, 0.5, 0.2)]
    assert choose(rows, 0.01, 5.0)["approach"] == "m"


def test_a_model_over_the_time_limit_cannot_win():
    rows = [row("slow", 0.99, 1.0, 9.0), row("fast", 0.90, 0.5, 0.5)]
    assert choose(rows, 0.01, 5.0)["approach"] == "fast"


def test_tie_is_broken_by_cross_source_recall_then_speed():
    rows = [row("text", 1.0, 0.0, 0.1), row("image", 0.995, 0.8, 0.9)]
    decision = choose(rows, 0.01, 5.0)
    assert decision["approach"] == "image"
    assert set(decision["tied"]) == {"text", "image"}
    rows = [row("a", 1.0, 0.5, 0.9), row("b", 1.0, 0.5, 0.2)]
    assert choose(rows, 0.01, 5.0)["approach"] == "b"


def test_a_clear_gap_is_not_a_tie():
    rows = [row("a", 0.95, 0.0, 0.1), row("b", 0.80, 1.0, 0.1)]
    decision = choose(rows, 0.01, 5.0)
    assert decision["approach"] == "a" and decision["tied"] == ["a"]


@pytest.fixture()
def frame():
    return pd.DataFrame(
        {
            "doc_id": list("abcdef"),
            "label": [1, 1, 1, 0, 0, 0],
            "source": ["merit", "merit", "synth", "synth", "synth", "synth"],
            "kind": ["transcript"] * 3 + ["letter", "letter", "registration"],
        }
    )


def test_worst_predictions_are_sorted_and_limited(frame):
    scores = [0.9, 0.1, 0.8, 0.2, 0.7, 0.95]
    worst = worst_predictions(frame, scores, n=3)
    assert list(worst["doc_id"]) == ["f", "b", "e"]
    assert worst["error"].is_monotonic_decreasing


def test_segment_table_puts_the_worst_segment_first(frame):
    scores = [0.9, 0.1, 0.8, 0.2, 0.7, 0.95]
    table = segment_table(frame, scores, 0.5)
    assert table.iloc[0]["kind"] == "registration" and table.iloc[0]["error_rate"] == 1.0
    assert table["n"].sum() == len(frame)


def test_final_scores_cannot_be_redone_for_a_new_choice():
    guard_final(None, "hf_image")
    guard_final({"chosen": "hf_image"}, "hf_image")
    with pytest.raises(SystemExit, match="used once"):
        guard_final({"chosen": "classical"}, "hf_image")


@pytest.mark.parametrize(
    ("precision_of_a", "winner"),
    [(0.60, "b"), (0.79, "b"), (0.80, "a"), (0.95), "a"],
)
def test_cross_source_recall_only_counts_with_enough_precision(precision_of_a, winner):
    rows = [
        row("a", 1.0, 1.0, 0.5, precision=precision_of_a),
        row("b", 1.0, 0.4, 0.5, precision=0.95),
    ]
    assert choose(rows, 0.01, 5.0, 0.80)["approach"] == winner
