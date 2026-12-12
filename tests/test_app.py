import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from app import build_demo, classify, warm_up
from transcript_check.predictor import Predictor


class ImageModel:
    uses_image = True
    uses_text = False

    def predict_proba(self, df):
        return np.array([1 - np.asarray(img).mean() / 255 for img in df["image"]])


@pytest.fixture
def predictor():
    return Predictor(ImageModel(), {"version": "v0007", "uses_image": True, "threshold": 0.5})


def test_good_page_shows_label_score_and_version(predictor):
    answer = classify(predictor, Image.new("L", (200, 300), 0))
    assert "Transcript" in answer and "100%" in answer and "v0007" in answer


@pytest.mark.parametrize("upload", [None, "does/not/exist.png"])
def test_bad_input_gives_a_message_not_a_traceback(predictor, upload):
    answer = classify(predictor, upload)
    assert answer.startswith("**Could not score this file.**")
    assert "Traceback" not in answer


def test_text_file_upload(predictor, tmp_path):
    path = tmp_path / "cv.txt"
    path.write_text("not an image")
    assert "cv.txt is not an image" in classify(predictor, str(path))


def test_demo_builds(predictor):
    assert build_demo(predictor) is not None


def test_missing_version_stops_with_a_clear_message(tmp_path):
    env = dict(os.environ, MODEL_ROOT=str(tmp_path), MODEL_VERSION="v9999")
    done = subprocess.run(
        [sys.executable, "-c", "import app; app.load_predictor()"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode != 0
    assert "cannot start" in done.stderr and "v9999" in done.stderr
    assert "Traceback" not in done.stderr


class BrokenModel:
    uses_image = True
    uses_text = False

    def predict_proba(self, df):
        raise RuntimeError("backbone failed to load")


def test_unexpected_error_gives_a_friendly_message(capsys):
    broken = Predictor(BrokenModel(), {"version": "v0001", "uses_image": True})
    answer = classify(broken, Image.new("L", (200, 300), 255))
    assert answer.startswith("**Something went wrong")
    assert "RuntimeError" not in answer
    assert "RuntimeError" in capsys.readouterr().err  # kept in the log


def test_warm_up_scores_a_blank_page(predictor, capsys):
    warm_up(predictor)
    assert "Warm-up prediction took" in capsys.readouterr().out
