"""A versioned folder of saved models: registry/v0001, registry/v0002, ...

Each version folder holds three files:

    model.joblib     the fitted model (for the Hugging Face models, only the small head)
    metadata.json    settings, scores, data fingerprint, library versions, model file hash
    MODEL_CARD.md    a short human-readable card, written by card.py

A version is never overwritten: saving again always makes a new folder. When a
version is loaded, the model file's hash is checked against metadata.json, so
a damaged or swapped file is refused instead of giving wrong answers.
"""

import hashlib
import json
import platform
import re
import time
from importlib import metadata as importlib_metadata
from pathlib import Path

import joblib

from transcript_check.card import write_card

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
VERSION_PATTERN = re.compile(r"^v\d{4}$")
TEXT_MODELS = ("ClassicalModel", "KeywordBaseline")
LIBRARIES = ("numpy", "pandas", "scikit-learn", "joblib", "pillow", "torch", "transformers")


class VersionNotFoundError(FileNotFoundError):
    """The asked-for version is not in the registry."""


class DamagedModelError(ValueError):
    """The model file does not match the hash saved when it was made."""


def file_hash(path):
    """The SHA-256 of a file's bytes, as hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def library_versions():
    """Versions of the libraries that matter for loading the model again."""
    found = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            found[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return found


def model_inputs(model):
    """(uses_image, uses_text) for a model.

    The Hugging Face models say so with .uses_image and .uses_text. The classical
    model and the keyword rule read OCR text but do not have these attributes.
    """
    if hasattr(model, "uses_image") or hasattr(model, "uses_text"):
        return bool(getattr(model, "uses_image", False)), bool(getattr(model, "uses_text", False))
    return False, type(model).__name__ in TEXT_MODELS


def list_versions(root):
    """Version names in the registry, oldest first. Empty if the folder is missing."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and VERSION_PATTERN.match(p.name))


def latest_version(root):
    """The newest version name, or None if the registry is empty."""
    versions = list_versions(root)
    return versions[-1] if versions else None


def _next_version(root):
    latest = latest_version(root)
    number = int(latest[1:]) + 1 if latest else 1
    return f"v{number:04d}"


def save_version(model, metadata, cfg):
    """Save a fitted model as a new version and return its name, for example "v0003".

    metadata is a dict from the caller (approach, backbone, settings, fingerprint,
    metrics, baselines, tied, git_commit, ...). The registry adds the version name,
    the time, library versions and the model file's hash.
    """
    root = Path(cfg.registry_dir)
    root.mkdir(parents=True, exist_ok=True)
    version = _next_version(root)
    folder = root / version
    folder.mkdir()  # exist_ok=False: two saves can never share a folder

    model_path = folder / MODEL_FILE
    joblib.dump(model, model_path)

    uses_image, uses_text = model_inputs(model)
    full = dict(metadata)
    full.update(
        {
            "version": version,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model_class": type(model).__name__,
            "uses_image": uses_image,
            "uses_text": uses_text,
            "threshold": cfg.threshold,
            "ocr_lang": cfg.ocr_lang,
            "model_file": MODEL_FILE,
            "model_sha256": file_hash(model_path),
            "libraries": library_versions(),
        }
    )
    (folder / METADATA_FILE).write_text(
        json.dumps(full, indent=2, default=str) + "\n", encoding="utf-8"
    )
    write_card(folder, full)
    return version


def _folder(root, version):
    if not isinstance(version, str) or not VERSION_PATTERN.match(version):
        raise VersionNotFoundError(f"{version!r} is not a version name. Use a name like v0001.")
    folder = Path(root) / version
    if not folder.is_dir():
        available = ", ".join(list_versions(root)) or "none"
        raise VersionNotFoundError(
            f"Version {version} is not in {root}. Available versions: {available}."
        )
    return folder


def read_metadata(root, version):
    """The metadata.json of one version, as a dict."""
    path = _folder(root, version) / METADATA_FILE
    if not path.exists():
        raise DamagedModelError(f"{path} is missing, so {version} cannot be trusted.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_version(root, version):
    """Load the model of one version. Refuses a file whose hash has changed."""
    meta = read_metadata(root, version)
    model_path = _folder(root, version) / meta.get("model_file", MODEL_FILE)
    if not model_path.exists():
        raise DamagedModelError(f"{model_path} is missing.")
    if file_hash(model_path) != meta.get("model_sha256"):
        raise DamagedModelError(
            f"{model_path} does not match the hash in {METADATA_FILE}. "
            "The file was changed or damaged after it was saved; it will not be loaded."
        )
    return joblib.load(model_path)
