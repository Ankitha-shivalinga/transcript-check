import pandas as pd
import pytest
from PIL import Image

from transcript_check import ocr

needs_tesseract = pytest.mark.skipif(
    not ocr.tesseract_available(), reason="Tesseract is not installed"
)


@needs_tesseract
def test_reads_the_title_of_a_stub_transcript():
    text = ocr.read_page("data/stub/images/x0001.png")
    assert "transcript" in text.lower()


@needs_tesseract
@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_blank_page_in_any_colour_mode_gives_no_text(mode):
    blank = Image.new(mode, (600, 800), "white")
    assert ocr.extract_text(blank).strip() == ""


@pytest.fixture
def fake_reader(monkeypatch):
    """Replace the real OCR with one that returns the path and counts calls."""
    calls = []

    def fake_read_page(path, lang="eng"):
        calls.append(path)
        return f"text of {path}"

    monkeypatch.setattr(ocr, "read_page", fake_read_page)
    return calls


def _pages(*ids):
    return pd.DataFrame({"doc_id": list(ids), "path": [f"{i}.png" for i in ids]})


def test_texts_come_back_in_row_order(tmp_path, fake_reader):
    texts = ocr.ocr_pages(_pages("b", "a", "c"), tmp_path / "cache.json")
    assert texts == ["text of b.png", "text of a.png", "text of c.png"]


def test_each_page_is_read_only_once(tmp_path, fake_reader):
    cache = tmp_path / "cache.json"
    ocr.ocr_pages(_pages("a", "b"), cache)
    ocr.ocr_pages(_pages("a", "b"), cache)
    assert fake_reader == ["a.png", "b.png"]


def test_only_new_pages_are_read(tmp_path, fake_reader):
    cache = tmp_path / "cache.json"
    ocr.ocr_pages(_pages("a"), cache)
    texts = ocr.ocr_pages(_pages("a", "b"), cache)
    assert fake_reader == ["a.png", "b.png"]
    assert texts == ["text of a.png", "text of b.png"]


def test_add_text_keeps_the_rows_and_adds_a_column(tmp_path, fake_reader):
    df = _pages("a", "b")
    out = ocr.add_text(df, tmp_path / "cache.json")
    assert list(out["text"]) == ["text of a.png", "text of b.png"]
    assert "text" not in df.columns  # the original table is not changed
