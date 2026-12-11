"""Approach C: a small pretrained text model on the OCR text."""

from __future__ import annotations

import numpy as np

from .hf_common import FrozenBackboneClassifier, text_key


class HFTextModel(FrozenBackboneClassifier):
    uses_text = True

    def __init__(
        self,
        backbone: str,
        cache_dir=None,
        C: float = 1.0,
        seed: int = 0,
        max_len: int = 256,
    ):
        super().__init__(backbone, cache_dir, C, seed)
        self.max_len = max_len

    def _load_backbone(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_grad_enabled(False)
        tokenizer = AutoTokenizer.from_pretrained(self.backbone_name)
        model = AutoModel.from_pretrained(self.backbone_name).eval()
        return tokenizer, model

    def _items(self, df):
        if "text" not in df.columns:
            raise ValueError(
                "The text model needs a 'text' column. "
                "Add it with ocr.add_text(df, ...)."
            )
        texts = df["text"].fillna("").astype(str).tolist()
        return texts, [text_key(t, str(self.max_len)) for t in texts]

    def _embed_batch(self, items) -> np.ndarray:
        import torch

        tokenizer, model = self._backbone
        encoded = tokenizer(
            list(items),
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        mean = torch.nn.functional.normalize(mean, dim=1)
        return mean.numpy()