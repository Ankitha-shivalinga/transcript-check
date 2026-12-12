"""Settings for the models, kept outside the code.

Precedence, from weakest to strongest:
    defaults in this file < configs/base.yaml < TCHECK_* environment variables < overrides

Data settings (paths, counts, split fractions) live in `data.py` as `DataSettings`.
This file reads the same YAML file but skips its `data:` block. Both read the
top-level `seed`, so one seed controls the whole run.
"""

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

ENV_PREFIX = "TCHECK_"
MODELS = ("majority", "keyword", "classical", "hf_image", "hf_text")


@dataclass(frozen=True)
class Config:
    seed: int = 42
    n_seeds: int = 3  # runs use seed, seed + 1, seed + 2 and report the mean and range
    model: str = "classical"
    threshold: float = 0.5  # a score at or above this is labelled "transcript"
    ocr_lang: str = "eng"  # Tesseract language
    ocr_cache: str = "data/ocr_text.json"  # saved OCR text, one entry per doc_id
    max_features: int = 20000  # TF-IDF: size of the vocabulary
    C: float = 1.0  # logistic regression: inverse regularization strength
    max_iter: int = 1000  # logistic regression: steps allowed to converge
    experiment: str = "transcript-check"
    tracking_dir: str = "runs"
    reports_dir: str = "reports"
    registry_dir: str = "registry"

    hf_image_model: str = "microsoft/dit-base-finetuned-rvlcdip"
    hf_text_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hf_text_max_len: int = 256
    head_C: float = 1.0
    embed_cache: str = "data/embeddings"
    tie_margin: float = 0.01
    max_predict_seconds: float = 5.0
    cross_train_source: str = "synth"
    cross_eval_source: str = "merit"
    cross_min_precision: float = 0.80

    def validate(self):
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")
        if not 0 < self.threshold < 1:
            raise ValueError(f"threshold must be between 0 and 1, got {self.threshold}")
        if self.n_seeds < 1:
            raise ValueError(f"n_seeds must be at least 1, got {self.n_seeds}")
        if self.C <= 0:
            raise ValueError(f"C must be positive, got {self.C}")
        if self.max_features < 1:
            raise ValueError(f"max_features must be at least 1, got {self.max_features}")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be at least 1, got {self.max_iter}")
        if not 0 <= self.tie_margin <= 1:
            raise ValueError(f"tie_margin must be between 0 and 1, got {self.tie_margin}")
        if self.max_predict_seconds <= 0:
            raise ValueError(f"max_predict_seconds must be above 0, got {self.max_predict_seconds}")
        if not 0 <= self.cross_min_precision <= 1:
            raise ValueError(
                f"cross_min_precision must be between 0 and 1, got {self.cross_min_precision}"
            )
        return self

    def as_dict(self):
        return asdict(self)


def _convert(name, value):
    """Turn a string from the environment into the type the field expects."""
    kind = {f.name: f.type for f in fields(Config)}[name]
    return kind(value)


def load_config(path="configs/base.yaml", overrides=None, environ=None):
    """Build a validated Config from a YAML file, the environment and overrides."""
    values = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        loaded.pop("data", None)  # read by data.load_settings, not here
        values.update(loaded)
    environ = os.environ if environ is None else environ
    names = {f.name for f in fields(Config)}
    for name in names:
        key = ENV_PREFIX + name.upper()
        if key in environ:
            values[name] = _convert(name, environ[key])
    values.update({k: v for k, v in (overrides or {}).items() if v is not None})
    unknown = set(values) - names
    if unknown:
        raise ValueError(f"unknown setting(s): {sorted(unknown)}")
    return Config(**values).validate()
