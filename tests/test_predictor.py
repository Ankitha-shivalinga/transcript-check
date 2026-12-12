import numpy as np
import pandas as pd
import pytest
from PIL import Image

from transcript_check import registry
from transcript_check.classical import ClassicalModel
from transcript_check.config import load_config
from transcript_check.predictor import InputError, Predictor, open_image


class ImageModel:
    """Scores a page by how dark it is. Picklable, needs no backbone."""

    uses_image = True
    uses_text = False

    def fit(self, train):
        return self

    def predict_proba(self, df):
        assert list(df.columns) == ["image"]
        return np.array([1 - np.asarray(img).mean() / 255 for img in df["image"]])


def page(colour=255, size=(200, 300)):
    return Image.new("L", size, colour)


@pytest.fixture
def image_predictor():
    meta = {"version": "v0001", "uses_image": True, "threshold": 0.5}
    return Predictor(ImageModel(), meta)


def test_score_is_between_zero_and_one(image_predictor):
    assert image_predictor.predict(page(0)) == pytest.approx(1.0)
    assert image_predictor.predict(page(255)) == pytest.approx(0.0)


def test_accepts_a_file_path(tmp_path, image_predictor):
    path = tmp_path / "page.png"
    page(0).save(path)
    assert image_predictor.predict(str(path)) == pytest.approx(1.0)


def test_colour_upload_is_made_greyscale():
    assert open_image(Image.new("RGB", (100, 100), "red")).mode == "L"


def test_text_model_gets_ocr_text():
    train = pd.DataFrame(
        {"text": ["transcript grade gpa credits", "invoice payment due"], "label": [1, 0]}
    )
    meta = {"version": "v0002", "uses_text": True, "threshold": 0.5}
    predictor = Predictor(ClassicalModel().fit(train), meta, ocr=lambda img: "transcript gpa")
    score = predictor.predict(page())
    assert predictor.label(score) == "transcript"


def test_no_upload(image_predictor):
    with pytest.raises(InputError, match="No file was uploaded"):
        image_predictor.predict(None)


@pytest.mark.parametrize(
    "content, message",
    [(b"hello, not a picture", "is not an image"), (b"", "is not an image")],
)
def test_non_image_file(tmp_path, image_predictor, content, message):
    path = tmp_path / "notes.txt"
    path.write_bytes(content)
    with pytest.raises(InputError, match=message):
        image_predictor.predict(str(path))


def test_tiny_image(image_predictor):
    with pytest.raises(InputError, match="too small"):
        image_predictor.predict(page(size=(10, 10)))


def test_loads_from_registry(tmp_path):
    cfg = load_config(None, overrides={"registry_dir": str(tmp_path)})
    registry.save_version(ImageModel(), {"approach": "test"}, cfg)
    version = registry.save_version(ImageModel(), {"approach": "test"}, cfg)
    predictor = Predictor.from_registry(tmp_path)  # newest by default
    assert predictor.version == version
    assert predictor.uses_image and not predictor.uses_text
    assert "v0002" in predictor.describe()


def test_from_env_with_missing_version(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_VERSION", "v9999")
    with pytest.raises(registry.VersionNotFoundError, match="v9999"):
        Predictor.from_env()


def test_timed_predict_reports_seconds(image_predictor):
    score, seconds = image_predictor.timed_predict(page())
    assert 0 <= score <= 1 and seconds >= 0
