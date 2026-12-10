import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from transcript_check.classical import ClassicalModel

TRAIN = pd.DataFrame(
    {
        "text": [
            "Unofficial transcript course grade credits cumulative gpa",
            "Grade report mathematics 85 science 90 gpa",
            "Statement of grades course credits earned",
            "Dear applicant, we are pleased to welcome you",
            "Invoice number 1042 amount due payment",
            "Resume work experience skills references",
        ],
        "label": [1, 1, 1, 0, 0, 0],
    }
)


def test_scores_a_transcript_above_a_letter():
    model = ClassicalModel().fit(TRAIN)
    val = pd.DataFrame({"text": ["Transcript: course grade gpa", "Dear applicant, welcome"]})
    scores = model.predict_proba(val)
    assert scores[0] > scores[1]


@pytest.mark.parametrize("C", [0.1, 1.0, 10.0])
def test_scores_are_between_0_and_1_with_one_per_row(C):
    scores = ClassicalModel(C=C).fit(TRAIN).predict_proba(TRAIN)
    assert scores.shape == (len(TRAIN),)
    assert np.all((scores >= 0) & (scores <= 1))


def test_same_data_gives_the_same_scores():
    first = ClassicalModel(seed=1).fit(TRAIN).predict_proba(TRAIN)
    second = ClassicalModel(seed=1).fit(TRAIN).predict_proba(TRAIN)
    assert np.array_equal(first, second)


def test_word_list_comes_from_training_rows_only():
    model = ClassicalModel().fit(TRAIN)
    model.predict_proba(pd.DataFrame({"text": ["zebra transcript"]}))
    vocabulary = model.pipeline.named_steps["tfidfvectorizer"].vocabulary_
    assert "transcript" in vocabulary
    assert "zebra" not in vocabulary


def test_top_words_point_the_right_way():
    towards_transcript, towards_not = ClassicalModel().fit(TRAIN).top_words(3)
    transcript_text = " ".join(TRAIN.loc[TRAIN["label"] == 1, "text"]).lower()
    other_text = " ".join(TRAIN.loc[TRAIN["label"] == 0, "text"]).lower()
    assert all(word in transcript_text for word in towards_transcript)
    assert all(word in other_text for word in towards_not)


def test_must_be_fitted_first():
    with pytest.raises(NotFittedError):
        ClassicalModel().predict_proba(pd.DataFrame({"text": ["transcript"]}))


def test_without_a_text_column_says_what_to_do():
    with pytest.raises(ValueError, match="ocr.add_text"):
        ClassicalModel().fit(pd.DataFrame({"label": [0, 1]}))
