"""Approach B: a pretrained image model (DiT) as a frozen feature extractor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .hf_common import FrozenBackboneClassifier, file_key


def to_rgb(item) -> Image.Image:
    """Accept a file path or a PIL image. Always return an RGB image."""
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    if isinstance(item, str | Path):
        with Image.open(item) as image:
            return image.convert("RGB")
    raise TypeError(f"Expected an image or a file path, got {type(item).__name__}.")


class HFImageModel(FrozenBackboneClassifier):
    uses_image = True

    def _load_backbone(self):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        torch.set_grad_enabled(False)
        processor = AutoImageProcessor.from_pretrained(self.backbone_name)
        model = AutoModel.from_pretrained(self.backbone_name).eval()
        return processor, model

    def _items(self, df):
        if "image" in df.columns:  # the app passes the uploaded picture itself
            return list(df["image"]), None
        if "path" in df.columns:  # training reads the files in the manifest
            paths = list(df["path"])
            return paths, [file_key(p) for p in paths]
        raise ValueError("The image model needs an 'image' or a 'path' column.")

    def _embed_batch(self, items) -> np.ndarray:
        import torch

        processor, model = self._backbone
        inputs = processor(images=[to_rgb(i) for i in items], return_tensors="pt")
        with torch.inference_mode():
            output = model(**inputs)
        return output.pooler_output.numpy()
