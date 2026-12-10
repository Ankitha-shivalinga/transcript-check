"""Approach A: OCR text, then TF-IDF, then logistic regression.

TF-IDF is a way to turn text into numbers: each word gets a score that is high
if the word appears often on this page but rarely on other pages. Logistic
regression then learns which words point to a transcript.

Follows the shared model interface: fit(train) and predict_proba(df). Like the
keyword baseline, it reads the OCR text from a 'text' column (see ocr.add_text).

TF-IDF learns its word list from the training rows only, inside the pipeline,
so no word from the validation or test rows leaks into training.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


class ClassicalModel:
    def __init__(self, max_features=20000, C=1.0, max_iter=1000, seed=42):
        self.pipeline = make_pipeline(
            TfidfVectorizer(lowercase=True, max_features=max_features),
            LogisticRegression(C=C, max_iter=max_iter, random_state=seed),
        )

    def fit(self, train):
        _check_text(train)
        self.pipeline.fit(train["text"].astype(str), train["label"])
        return self

    def predict_proba(self, df):
        """The chance that each row is a transcript, between 0 and 1."""
        _check_text(df)
        return self.pipeline.predict_proba(df["text"].astype(str))[:, 1]

    def top_words(self, n=10):
        """The n words that push most towards 'transcript', then towards 'not'."""
        tfidf = self.pipeline.named_steps["tfidfvectorizer"]
        logreg = self.pipeline.named_steps["logisticregression"]
        words = tfidf.get_feature_names_out()
        order = logreg.coef_[0].argsort()
        towards_transcript = [str(w) for w in words[order[::-1][:n]]]
        towards_not = [str(w) for w in words[order[:n]]]
        return towards_transcript, towards_not


def _check_text(df):
    if "text" not in df.columns:
        raise ValueError("df needs a 'text' column; add it with ocr.add_text")
