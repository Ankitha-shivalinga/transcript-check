"""Step 3 check: do both Hugging Face models load, and how fast is one prediction?

Run from the repository root:  python check_backbones.py
"""

import sys
import time

import pandas as pd
from PIL import Image

from transcript_check.config import Config
from transcript_check.hf_image import HFImageModel
from transcript_check.hf_text import HFTextModel

cfg = Config()
image_name = sys.argv[1] if len(sys.argv) > 1 else cfg.hf_image_model
text_name = sys.argv[2] if len(sys.argv) > 2 else cfg.hf_text_model

manifest = pd.read_csv("data/manifest.csv")
row = manifest.iloc[0]
picture = Image.open(row["path"]).convert("RGB")
print("page:", row["doc_id"], "label", row["label"], "picture size", picture.size)

image_model = HFImageModel(image_name)
started = time.perf_counter()
vector = image_model.embed(pd.DataFrame({"image": [picture]}))
print("image model:", image_name)
print(
    "  embedding shape:",
    vector.shape,
    f"first call {time.perf_counter() - started:.1f}s",
)
started = time.perf_counter()
image_model.embed(pd.DataFrame({"image": [picture]}))
print(f"  second call {time.perf_counter() - started:.2f}s")

text_model = HFTextModel(text_name, max_len=cfg.hf_text_max_len)
sample = "Official transcript. Course, credits, grade, GPA."
started = time.perf_counter()
vector = text_model.embed(pd.DataFrame({"text": [sample]}))
print("text model:", text_name)
print(
    "  embedding shape:",
    vector.shape,
    f"first call {time.perf_counter() - started:.1f}s",
)
