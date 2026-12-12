"""Score one uploaded page with a saved model version. Used by app.py.

    predictor = Predictor.from_registry("registry", "v0001")
    score = predictor.predict(image)   # 0 to 1, the chance the page is a transcript

The predictor builds the same one-row DataFrame the models saw in training:
an 'image' column for image models and a 'text' column (OCR) for text models.
Bad input raises InputError with a message a user can act on.
"""

import os
import time
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

from transcript_check import registry

MIN_SIDE = 64  # pixels; anything smaller cannot hold a readable page
DEFAULT_ROOT = "registry"


class InputError(ValueError):
    """The upload cannot be scored. The message is shown to the user as is."""


def open_image(upload):
    """Turn an upload (PIL image, file path, or Gradio file) into a PIL image."""
    if upload is None:
        raise InputError("No file was uploaded. Please upload an image of one page.")
    if isinstance(upload, Image.Image):
        image = upload
    else:
        path = getattr(upload, "name", upload)
        if not isinstance(path, str | Path) or not Path(path).is_file():
            raise InputError("The upload could not be read. Please upload an image file.")
        try:
            with Image.open(path) as opened:
                opened.load()
                image = opened.copy()
        except (UnidentifiedImageError, OSError) as err:
            raise InputError(
                f"{Path(path).name} is not an image. Please upload a PNG or JPG of one page."
            ) from err
    if min(image.size) < MIN_SIDE:
        raise InputError(
            f"The image is {image.size[0]}x{image.size[1]} pixels, too small to read. "
            f"Please upload a page at least {MIN_SIDE} pixels on each side."
        )
    # Training pages were greyscale; models convert to what they need from here.
    return image.convert("L")


class Predictor:
    def __init__(self, model, metadata, ocr=None):
        self.model = model
        self.metadata = metadata
        self.version = metadata.get("version", "unknown")
        self.threshold = float(metadata.get("threshold", 0.5))
        self.ocr_lang = metadata.get("ocr_lang", "eng")
        self.uses_image = bool(metadata.get("uses_image", False))
        self.uses_text = bool(metadata.get("uses_text", False))
        self._ocr = ocr  # a function image -> text; tests pass a fake one

    @classmethod
    def from_registry(cls, root=DEFAULT_ROOT, version=None):
        """Load a saved version. With no version, the newest one is used."""
        version = version or registry.latest_version(root)
        if version is None:
            raise registry.VersionNotFoundError(
                f"There are no saved versions in {root}. Run the training command first."
            )
        meta = registry.read_metadata(root, version)
        return cls(registry.load_version(root, version), meta)

    @classmethod
    def from_env(cls):
        """Load the version named by MODEL_ROOT and MODEL_VERSION, as the Space does."""
        root = os.environ.get("MODEL_ROOT", DEFAULT_ROOT)
        version = os.environ.get("MODEL_VERSION") or None
        return cls.from_registry(root, version)

    def read_text(self, image):
        if self._ocr is None:
            from transcript_check.ocr import extract_text

            return extract_text(image, self.ocr_lang)
        return self._ocr(image)

    def features(self, image):
        row = {}
        if self.uses_image:
            row["image"] = [image]
        if self.uses_text:
            row["text"] = [self.read_text(image)]
        return pd.DataFrame(row, index=[0])

    def predict(self, upload):
        """The chance (0 to 1) that the uploaded page is a transcript."""
        image = open_image(upload)
        score = float(self.model.predict_proba(self.features(image))[0])
        return min(max(score, 0.0), 1.0)

    def timed_predict(self, upload):
        """(score, seconds) for one upload, OCR included."""
        start = time.perf_counter()
        score = self.predict(upload)
        return score, time.perf_counter() - start

    def label(self, score):
        return "transcript" if score >= self.threshold else "not a transcript"

    def describe(self):
        """One line for the log when the app starts."""
        reads = [
            n for n, used in (("image", self.uses_image), ("OCR text", self.uses_text)) if used
        ]
        return (
            f"Transcript Check loaded {self.version} "
            f"({self.metadata.get('approach', self.metadata.get('model_class', 'model'))}, "
            f"reads {' + '.join(reads) or 'nothing'}, threshold {self.threshold})"
        )
