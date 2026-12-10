"""Two baselines that every real model must beat.

Both follow the shared model interface: fit(train) and predict_proba(df), which
returns the chance that each row is a transcript, between 0 and 1.

Text models read the OCR text from a 'text' column. Add it with ocr.add_text.
"""

import numpy as np

KEYWORDS = ("transcript", "grade", "gpa", "credits")


class MajorityBaseline:
    """Always gives the same answer: the label that appears most in the training rows."""

    def __init__(self):
        self.label = None

    def fit(self, train):
        self.label = int(train["label"].mode()[0])
        return self

    def predict_proba(self, df):
        if self.label is None:
            raise RuntimeError("call fit before predict_proba")
        return np.full(len(df), float(self.label))


class KeywordBaseline:
    """Scores a page by the share of KEYWORDS found in its OCR text.

    It learns nothing, so fit does nothing. With 4 keywords and a threshold of
    0.5, a page needs 2 or more of them to be called a transcript.
    """

    def __init__(self, keywords=KEYWORDS):
        self.keywords = tuple(k.lower() for k in keywords)

    def fit(self, train):
        return self

    def predict_proba(self, df):
        if "text" not in df.columns:
            raise ValueError("df needs a 'text' column; add it with ocr.add_text")
        scores = []
        for text in df["text"]:
            text = str(text).lower()
            found = sum(1 for k in self.keywords if k in text)
            scores.append(found / len(self.keywords))
        return np.array(scores)
