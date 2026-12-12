"""Shared test helpers. Tiny models are built on disk, so no test downloads anything."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from transcript_check.config import Config


def _tiny_image_model(folder):
    from transformers import BeitConfig, BeitImageProcessor, BeitModel

    config = BeitConfig(
        image_size=32,
        patch_size=16,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        use_mean_pooling=True,
    )
    BeitModel(config).save_pretrained(folder)
    BeitImageProcessor(size={"height": 32, "width": 32}, do_center_crop=False).save_pretrained(
        folder
    )


def _tiny_text_model(folder):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    words = ["transcript", "credits", "grade", "school", "letter", "official", "dear"]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    (folder / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(vocab_file=str(folder / "vocab.txt")).save_pretrained(folder)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
    )
    BertModel(config).save_pretrained(folder)


@pytest.fixture(scope="session")
def tiny_image_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny_image")
    _tiny_image_model(folder)
    return str(folder)


@pytest.fixture(scope="session")
def tiny_text_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny_text")
    _tiny_text_model(folder)
    return str(folder)


def _page(path, label, seed):
    """Draw a small fake page. Transcripts get a table of lines, others a letter."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (64 + 2 * (seed % 5), 80), "white")
    draw = ImageDraw.Draw(image)
    lines = 9 if label == 1 else 3
    for row in range(lines):
        y = 6 + row * 8
        draw.line([(4, y), (int(30 + rng.integers(0, 30)), y)], fill="black", width=2)
    image.save(path)


@pytest.fixture(scope="session")
def p3_manifest(tmp_path_factory):
    """44 pages from 2 sources, grouped splits, like the real manifest."""
    folder = tmp_path_factory.mktemp("pages")
    rows = []
    plan = [
        ("synth", "transcript", 1, "train", 10),
        ("synth", "school_letter", 0, "train", 10),
        ("merit", "transcript", 1, "train", 6),
        ("synth", "transcript", 1, "val", 4),
        ("synth", "school_letter", 0, "val", 4),
        ("merit", "transcript", 1, "val", 2),
        ("synth", "transcript", 1, "test", 4),
        ("synth", "school_letter", 0, "test", 4),
    ]
    count = 0
    for source, kind, label, split, n in plan:
        for _ in range(n):
            count += 1
            path = folder / f"d{count:03d}.png"
            _page(path, label, count)
            rows.append(
                {
                    "doc_id": f"d{count:03d}",
                    "path": str(path),
                    "label": label,
                    "source": source,
                    "kind": kind,
                    "group_id": f"{source}_{kind}_{split}",
                    "split": split,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture()
def p3_train(p3_manifest):
    return p3_manifest[p3_manifest["split"] == "train"]


@pytest.fixture()
def p3_cfg(tiny_image_dir, tiny_text_dir, tmp_path):
    import dataclasses

    wanted = {
        "hf_image_model": tiny_image_dir,
        "hf_text_model": tiny_text_dir,
        "embed_cache": str(tmp_path / "emb"),
        "registry_dir": str(tmp_path / "registry"),
        "runs_path": str(tmp_path / "runs.jsonl"),
        "reports_dir": str(tmp_path / "reports"),
    }
    names = {f.name for f in dataclasses.fields(Config)}
    return Config(**{k: v for k, v in wanted.items() if k in names})
