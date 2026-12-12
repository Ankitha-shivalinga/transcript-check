import pytest

from transcript_check.card import MISSING, make_card, write_card

META = {
    "version": "v0003",
    "approach": "hf_image",
    "backbone": "microsoft/dit-base-finetuned-rvlcdip",
    "uses_image": True,
    "uses_text": False,
    "threshold": 0.5,
    "fingerprint": "effd1e99",
    "metrics": {"val_f1_mean": 0.987654, "val_recall_mean": 1.0},
    "model_file": "model.joblib",
    "model_sha256": "f" * 64,
}


def test_card_names_version_backbone_and_fingerprint():
    card = make_card(META)
    assert card.startswith("# Model card: Transcript Check v0003")
    assert "microsoft/dit-base-finetuned-rvlcdip" in card
    assert "effd1e99" in card
    assert "Reads: the page image" in card


def test_metrics_are_rounded_in_a_table():
    card = make_card(META)
    assert "| val_f1_mean | 0.988 |" in card


@pytest.mark.parametrize("key", ["backbone", "fingerprint", "metrics", "git_commit"])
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
