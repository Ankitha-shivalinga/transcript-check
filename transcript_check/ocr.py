"""Read the text on a page image with Tesseract OCR.

Run from the repository root to read every page once and save the text:

    python -m transcript_check.ocr

One page takes about 1 second, so the baselines and the classical model use the
saved text in data/ocr_text.json instead of reading the pages again. The text is
keyed by doc_id, so delete that file if you rebuild the data with new settings.
"""

import argparse
import json
import shutil
from pathlib import Path

import pytesseract
from PIL import Image

from transcript_check.config import load_config
from transcript_check.data import load_manifest, load_settings


def tesseract_available():
    """True if the Tesseract program can be found."""
    return shutil.which("tesseract") is not None


def extract_text(image, lang="eng"):
    """The text on one page image, as one string."""
    return pytesseract.image_to_string(image.convert("L"), lang=lang)


def read_page(path, lang="eng"):
    """The text on the page image saved at path."""
    with Image.open(path) as image:
        return extract_text(image, lang)


def _save(cache, cache_path):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")


def ocr_pages(df, cache_path, lang="eng"):
    """The text of every row in df, in the same order.

    Pages already in the cache file are not read again. The cache is saved
    every 50 pages, so a stopped run can carry on where it left off.
    """
    cache_path = Path(cache_path)
    cache = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    missing = [row for row in df.itertuples() if row.doc_id not in cache]
    for i, row in enumerate(missing, start=1):
        cache[row.doc_id] = read_page(row.path, lang)
        if i % 50 == 0 or i == len(missing):
            print(f"  OCR: {i}/{len(missing)} pages")
            _save(cache, cache_path)
    return [cache[doc_id] for doc_id in df["doc_id"]]


def add_text(df, cache_path, lang="eng"):
    """A copy of df with a 'text' column: the OCR text of each page."""
    out = df.copy()
    out["text"] = ocr_pages(df, cache_path, lang)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read every page once and save the text.")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    df = load_manifest(load_settings(args.config).manifest_path)
    texts = ocr_pages(df, cfg.ocr_cache, cfg.ocr_lang)
    print(f"Text for {len(texts)} pages is in {cfg.ocr_cache}")


if __name__ == "__main__":
    main()
