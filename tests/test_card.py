import pytest

from transcript_check.card import MISSING, make_card, write_card

# The layout cli.py saves: metrics = {validation row, test metrics},
# baselines = {validation rows, test metrics by name}.
VAL_ROW = {
    "approach": "hf_image_dit",
    "kind": "model",
    "f1_mean": 0.987654,
    "f1_min": 0.98,
    "f1_max": 0.995,
    "recall_mean": 1.0,
    "recall_min": 1.0,
    "recall_max": 1.0,
    "precision_mean": 0.97,
    "cross_source_recall": 0.2062,
    "seconds_per_prediction": 0.478,
}
META = {
    "version": "v0003",
    "approach": "hf_image_dit",
    "backbone": "microsoft/dit-base-finetuned-rvlcdip",
    "uses_image": True,
    "uses_text": False,
    "threshold": 0.5,
    "fingerprint": "effd1e99",
    "settings": {"seed": 42, "n_seeds": 3},
    "metrics": {
        "validation": VAL_ROW,
        "test": {"f1": 0.96, "recall": 0.95, "precision": 0.97},
    },
    "baselines": {
        "validation": [
            {"approach": "majority", "f1_mean": 0.0, "recall_mean": 0.0},
            {"approach": "keyword_rule", "f1_mean": 0.9189, "recall_mean": 1.0},
        ],
        "test": {
            "majority": {"f1": 0.0, "recall": 0.0},
            "keyword_rule": {"f1": 0.91, "recall": 1.0},
        },
    },
    "tied": ["classical_tfidf", "hf_image_dit"],
    "model_file": "model.joblib",
    "model_sha256": "f" * 64,
}


def test_card_names_version_backbone_and_fingerprint():
    card = make_card(META)
    assert card.startswith("# Model card: Transcript Check v0003")
    assert "microsoft/dit-base-finetuned-rvlcdip" in card
    assert "effd1e99" in card
    assert "Reads: the page image" in card


def test_validation_shows_mean_and_range_and_test_is_separate():
    card = make_card(META)
    assert "| Validation, mean of seeds (range) | 0.988 (0.980 to 0.995) |" in card
    assert "| Test, scored once | 0.960 | 0.950 | 0.970 |" in card
    assert "{" not in card.split("## Results")[1]  # no raw dicts printed


def test_baselines_table_has_validation_and_test():
    card = make_card(META)
    assert "| keyword_rule | 0.919 | 1.000 | 0.910 | 1.000 |" in card
    assert "| majority |" in card


def test_data_heading_and_seeds():
    card = make_card(META)
    assert "## Data" in card
    assert "Seeds: 42, 43, 44" in card


def test_limits_state_cross_source_recall():
    limits = make_card(META).split("## Limits")[1]
    assert "Cross-source recall is 0.206" in limits


def test_tied_models_are_listed():
    assert "Tied on validation F1: classical_tfidf, hf_image_dit" in make_card(META)


def test_flat_metrics_still_work():
    meta = {**META, "metrics": {"f1": 0.9, "recall": 0.8}}
    card = make_card(meta)
    assert "| Validation, mean of seeds (range) | 0.900 | 0.800 |" in card


@pytest.mark.parametrize("key", ["backbone", "fingerprint", "metrics", "baselines", "git_commit"])
def test_missing_fields_say_not_recorded(key):
    meta = {k: v for k, v in META.items() if k != key}
    assert MISSING in make_card(meta)


def test_card_always_states_limits():
    assert "synthetic" in make_card({})
    assert "forged" in make_card({})


def test_write_card(tmp_path):
    path = write_card(tmp_path, META)
    assert path.name == "MODEL_CARD.md"
    assert path.read_text(encoding="utf-8") == make_card(META)
