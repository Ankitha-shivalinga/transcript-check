"""Shared parts of the two Hugging Face approaches.

A big pretrained model turns each input into a list of numbers (an embedding).
We never change that model. We only train a small logistic-regression head on
the embeddings. That head is the only thing that gets saved.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BATCH = 16


def file_key(path) -> str:
    """A short fingerprint of a file's bytes, so a changed image is re-embedded."""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def text_key(text: str, extra: str = "") -> str:
    return hashlib.sha1((extra + "|" + text).encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Embeddings saved on disk, one file per backbone, so a rerun is fast."""

    def __init__(self, folder, backbone_name: str):
        slug = backbone_name.replace("/", "__").replace("\\", "__").replace(":", "_")
        self.path = Path(folder) / f"{slug}.npz"
        self.vectors: dict[str, np.ndarray] = {}
        if self.path.exists():
            with np.load(self.path) as data:
                self.vectors = dict(
                    zip(data["keys"].tolist(), data["vecs"], strict=True)
                )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self.vectors), dtype=str)
        vecs = (
            np.stack(list(self.vectors.values())) if self.vectors else np.zeros((0, 1))
        )
        np.savez(self.path, keys=keys, vecs=vecs)


class FrozenBackboneClassifier:
    """fit(train) and predict_proba(df), as in the team's model interface."""

    uses_image = False
    uses_text = False

    def __init__(self, backbone: str, cache_dir=None, C: float = 1.0, seed: int = 0):
        self.backbone_name = backbone
        self.cache_dir = cache_dir
        self.C = C
        self.seed = seed
        self._head = None
        self._backbone = None  # loaded the first time it is needed

    # --- parts each approach fills in ---
    def _load_backbone(self):
        raise NotImplementedError

    def _items(self, df):
        """Return (items, keys). keys is None when nothing should be cached."""
        raise NotImplementedError

    def _embed_batch(self, items) -> np.ndarray:
        raise NotImplementedError

    # --- shared ---
    def embed(self, df) -> np.ndarray:
        items, keys = self._items(df)
        cache = None
        if keys is not None and self.cache_dir:
            cache = EmbeddingCache(self.cache_dir, self.backbone_name)
        if keys is None:
            todo = list(range(len(items)))  # nothing to look up: embed everything
        else:
            have = cache.vectors if cache is not None else {}
            todo = [i for i, key in enumerate(keys) if key not in have]
        computed: dict[int, np.ndarray] = {}
        for start in range(0, len(todo), BATCH):
            chunk = todo[start : start + BATCH]
            if self._backbone is None:
                self._backbone = self._load_backbone()
            vecs = self._embed_batch([items[i] for i in chunk])
            for i, vec in zip(chunk, vecs, strict=True):
                computed[i] = vec
                if cache is not None:
                    cache.vectors[keys[i]] = vec
            if cache is not None:
                cache.save()  # saved after every batch, so a crash loses little
            if len(todo) > BATCH:
                print(
                    f"  embedded {min(start + BATCH, len(todo))} of {len(todo)}",
                    flush=True,
                )
        if cache is not None:
            return np.stack([cache.vectors[k] for k in keys])
        return np.stack([computed[i] for i in range(len(items))])

    def fit(self, train) -> None:
        features = self.embed(train)
        labels = train["label"].to_numpy()
        head = LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed)
        self._head = make_pipeline(StandardScaler(), head).fit(features, labels)

    def predict_proba(self, df) -> np.ndarray:
        if self._head is None:
            raise RuntimeError(
                "This model has not been fitted yet. Call fit(train) first."
            )
        return self._head.predict_proba(self.embed(df))[:, 1]

    def __getstate__(self):
        """Pickle only the small head, never the big backbone or the cache."""
        state = self.__dict__.copy()
        state["_backbone"] = None
        state["cache_dir"] = None
        return state