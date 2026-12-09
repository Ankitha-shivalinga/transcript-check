import dataclasses

import pytest

from transcript_check import data
from transcript_check.config import Config, load_config


def test_defaults_are_valid():
    cfg = load_config(path=None, environ={})
    assert cfg.model == "classical"
    assert cfg.seed == 42


def test_repo_yaml_loads_and_skips_the_data_block():
    cfg = load_config(environ={})
    assert cfg.model == "classical"
    assert "n_merit" not in cfg.as_dict()


def test_config_and_data_share_one_seed(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("seed: 5\ndata:\n  n_merit: 10\n")
    assert load_config(f, environ={}).seed == 5
    assert data.load_settings(f).seed == 5


def test_precedence_file_then_env_then_override(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("model: keyword\nthreshold: 0.7\nseed: 1\n")
    cfg = load_config(f, environ={})
    assert (cfg.model, cfg.threshold, cfg.seed) == ("keyword", 0.7, 1)
    cfg = load_config(f, environ={"TCHECK_SEED": "2"})
    assert cfg.seed == 2
    cfg = load_config(f, {"seed": 3}, environ={"TCHECK_SEED": "2"})
    assert cfg.seed == 3


@pytest.mark.parametrize(
    ("key", "text", "expected"),
    [
        ("TCHECK_SEED", "7", 7),
        ("TCHECK_THRESHOLD", "0.3", 0.3),
        ("TCHECK_MODEL", "hf_image", "hf_image"),
    ],
)
def test_env_values_get_the_right_type(key, text, expected):
    cfg = load_config(path=None, environ={key: text})
    value = cfg.as_dict()[key.removeprefix("TCHECK_").lower()]
    assert value == expected
    assert type(value) is type(expected)


def test_none_override_is_ignored():
    assert load_config(path=None, overrides={"seed": None}, environ={}).seed == Config().seed


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"model": "svm"}, "model must be"),
        ({"threshold": 1.5}, "threshold must be"),
        ({"threshold": 0}, "threshold must be"),
        ({"C": -1}, "C must be positive"),
        ({"n_seeds": 0}, "n_seeds must be"),
        ({"max_features": 0}, "max_features must be"),
    ],
)
def test_bad_values_fail_loudly(setting, message):
    with pytest.raises(ValueError, match=message):
        load_config(path=None, overrides=setting, environ={})


def test_typo_in_yaml_is_rejected(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("tresh: 0.5\n")
    with pytest.raises(ValueError, match="unknown setting"):
        load_config(f, environ={})


def test_config_cannot_be_changed_after_it_is_built():
    cfg = load_config(path=None, environ={})
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 1
