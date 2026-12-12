import pickle

import pandas as pd
import pytest
from PIL import Image

from transcript_check.hf_common import EmbeddingCache
from transcript_check.hf_image import HFImageModel, to_rgb
from transcript_check.hf_text import HFTextModel


def make_model(kind, p3_cfg, seed=0):
    if kind == "image":
        return HFImageModel(p3_cfg.hf_image_model, None, p3_cfg.head_C, seed)
    return HFTextModel(p3_cfg.hf_text_model, None, p3_cfg.head_C, seed, 16)


def with_text(frame):
    out = frame.copy()
    out["text"] = [
        "official transcript credits grade" if y else "dear school letter" for y in out["label"]
    ]
    return out


@pytest.mark.parametrize("kind", ["image", "text"])
def test_scores_are_between_zero_and_one(kind, p3_cfg, p3_train):
    model = make_model(kind, p3_cfg)
    frame = with_text(p3_train)
    model.fit(frame)
    scores = model.predict_proba(frame)
    assert scores.shape == (len(frame),)
    assert ((scores >= 0) & (scores <= 1)).all()


@pytest.mark.parametrize("kind", ["image", "text"])
def test_same_seed_gives_the_same_scores(kind, p3_cfg, p3_train):
    frame = with_text(p3_train)
    first, second = make_model(kind, p3_cfg, 3), make_model(kind, p3_cfg, 3)
    first.fit(frame)
    second.fit(frame)
    assert (first.predict_proba(frame) == second.predict_proba(frame)).all()


def test_image_model_accepts_the_picture_itself(p3_cfg, p3_train):
    """The app has a picture, not a file path. Both ways must agree."""
    model = make_model("image", p3_cfg)
    model.fit(p3_train)
    rows = p3_train.head(4)
    by_path = model.predict_proba(rows)
    pictures = pd.DataFrame({"image": [Image.open(p) for p in rows["path"]]})
    assert by_path == pytest.approx(model.predict_proba(pictures), abs=1e-6)


@pytest.mark.parametrize("kind", ["image", "text"])
def test_saved_model_holds_only_the_small_head(kind, p3_cfg, p3_train):
    frame = with_text(p3_train)
    model = make_model(kind, p3_cfg)
    model.fit(frame)
    before = model.predict_proba(frame)
    state = model.__getstate__()
    assert state["_backbone"] is None and state["cache_dir"] is None
    reloaded = pickle.loads(pickle.dumps(model))
    assert reloaded._backbone is None
    assert reloaded.predict_proba(frame) == pytest.approx(before, abs=1e-6)


def test_second_run_reads_embeddings_from_the_cache(p3_cfg, p3_train, monkeypatch):
    model = HFImageModel(p3_cfg.hf_image_model, p3_cfg.embed_cache, p3_cfg.head_C, 0)
    model.fit(p3_train)
    again = HFImageModel(p3_cfg.hf_image_model, p3_cfg.embed_cache, p3_cfg.head_C, 0)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the backbone should not run when the cache has the rows")

    monkeypatch.setattr(again, "_load_backbone", forbidden)
    again.fit(p3_train)  # would raise if it tried to embed anything


def test_unfitted_model_says_so(p3_cfg, p3_train):
    with pytest.raises(RuntimeError, match="not been fitted"):
        make_model("image", p3_cfg).predict_proba(p3_train)


@pytest.mark.parametrize(
    ("kind", "words"),
    [("image", "'image' or a 'path'"), ("text", "'text' column")],
)
def test_missing_column_gives_a_clear_message(kind, words, p3_cfg):
    model = make_model(kind, p3_cfg)
    with pytest.raises(ValueError, match=words):
        model.embed(pd.DataFrame({"unrelated": [1, 2]}))


def test_to_rgb_rejects_other_types():
    with pytest.raises(TypeError, match="image or a file path"):
        to_rgb(123)


def test_a_crash_midway_keeps_the_embeddings_already_done(p3_cfg, p3_train, monkeypatch):
    """A slow laptop can crash. The next run must not start from zero."""
    monkeypatch.setattr("transcript_check.hf_common.BATCH", 4)
    model = HFImageModel(p3_cfg.hf_image_model, p3_cfg.embed_cache, p3_cfg.head_C, 0)
    real = model._embed_batch
    calls = {"n": 0}

    def crash_on_third(items):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("laptop crashed")
        return real(items)

    monkeypatch.setattr(model, "_embed_batch", crash_on_third)
    with pytest.raises(RuntimeError, match="crashed"):
        model.embed(p3_train)
    kept = EmbeddingCache(p3_cfg.embed_cache, p3_cfg.hf_image_model)
    assert len(kept.vectors) == 8  # two batches of four were saved
