import json

import pandas as pd
import pytest

from transcript_check import registry
from transcript_check.classical import ClassicalModel
from transcript_check.config import load_config

TRAIN = pd.DataFrame(
    {
        "text": [
            "transcript course grade credits gpa",
            "statement of grades credits earned",
            "invoice amount due payment",
            "dear applicant welcome letter",
        ],
        "label": [1, 1, 0, 0],
    }
)
META = {"approach": "classical", "fingerprint": "abc123", "metrics": {"f1": 1.0}}


@pytest.fixture
def cfg(tmp_path):
    return load_config(None, overrides={"registry_dir": str(tmp_path / "registry")})


@pytest.fixture
def model():
    return ClassicalModel().fit(TRAIN)


def test_two_saves_make_two_versions(cfg, model):
    assert registry.save_version(model, META, cfg) == "v0001"
    assert registry.save_version(model, META, cfg) == "v0002"
    assert registry.list_versions(cfg.registry_dir) == ["v0001", "v0002"]


def test_saving_never_overwrites(cfg, model):
    registry.save_version(model, META, cfg)
    first = (registry.Path(cfg.registry_dir) / "v0001" / "metadata.json").read_text()
    registry.save_version(model, {**META, "approach": "other"}, cfg)
    again = (registry.Path(cfg.registry_dir) / "v0001" / "metadata.json").read_text()
    assert first == again


def test_loaded_model_gives_the_same_scores(cfg, model):
    version = registry.save_version(model, META, cfg)
    loaded = registry.load_version(cfg.registry_dir, version)
    assert list(loaded.predict_proba(TRAIN)) == list(model.predict_proba(TRAIN))


def test_metadata_keeps_caller_fields_and_adds_hash(cfg, model):
    version = registry.save_version(model, META, cfg)
    meta = registry.read_metadata(cfg.registry_dir, version)
    assert meta["fingerprint"] == "abc123"
    assert meta["version"] == version
    assert meta["uses_text"] is True and meta["uses_image"] is False
    assert len(meta["model_sha256"]) == 64
    assert "python" in meta["libraries"]


def test_damaged_file_is_refused(cfg, model):
    version = registry.save_version(model, META, cfg)
    path = registry.Path(cfg.registry_dir) / version / registry.MODEL_FILE
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(registry.DamagedModelError, match="does not match"):
        registry.load_version(cfg.registry_dir, version)


def test_changed_hash_in_metadata_is_refused(cfg, model):
    version = registry.save_version(model, META, cfg)
    meta_path = registry.Path(cfg.registry_dir) / version / registry.METADATA_FILE
    meta = json.loads(meta_path.read_text())
    meta["model_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(registry.DamagedModelError):
        registry.load_version(cfg.registry_dir, version)


@pytest.mark.parametrize("version", ["v9999", "latest", "../v0001", "", None])
def test_unknown_version_gives_a_clear_message(cfg, model, version):
    registry.save_version(model, META, cfg)
    with pytest.raises(registry.VersionNotFoundError, match="v0001"):
        registry.load_version(cfg.registry_dir, version)


def test_empty_registry(tmp_path):
    assert registry.list_versions(tmp_path / "nothing") == []
    assert registry.latest_version(tmp_path / "nothing") is None


def test_model_card_is_written(cfg, model):
    version = registry.save_version(model, META, cfg)
    card = (registry.Path(cfg.registry_dir) / version / "MODEL_CARD.md").read_text()
    assert version in card and "abc123" in card
