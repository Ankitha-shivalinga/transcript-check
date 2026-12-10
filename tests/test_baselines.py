import numpy as np
import pandas as pd
import pytest

from transcript_check.baselines import KeywordBaseline, MajorityBaseline


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ([0, 0, 1], 0.0),
        ([1, 1, 0], 1.0),
    ],
)
def test_majority_answers_the_commonest_training_label(labels, expected):
    model = MajorityBaseline().fit(pd.DataFrame({"label": labels}))
    scores = model.predict_proba(pd.DataFrame({"label": [0, 1, 1, 0]}))
    assert list(scores) == [expected] * 4


def test_majority_must_be_fitted_first():
    with pytest.raises(RuntimeError, match="call fit"):
        MajorityBaseline().predict_proba(pd.DataFrame({"label": [0]}))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # a transcript: course lines with grades, a GPA and credits
        ("UNOFFICIAL TRANSCRIPT\nCourse Grade Credits\nCUMULATIVE GPA: 3.68/4.30", 1.0),
        # a transcript that is not titled "transcript" (like the MERIT pages)
        ("Grade Report\nMathematics 85\nCUMULATIVE GPA: 3.68/4.30", 0.5),
        # a hard negative: a school letter that mentions a GPA
        ("To whom it may concern,\nThe student holds a cumulative GPA of 3.4.", 0.25),
        # a hard negative: a course registration lists grade level and credits
        ("Course Registration\nGrade level: 12\nTotal credits: 15", 0.5),
        # an easy negative
        ("Invoice number 1042, amount due", 0.0),
        ("", 0.0),
    ],
)
def test_keyword_score_is_the_share_of_keywords_found(text, expected):
    scores = KeywordBaseline().predict_proba(pd.DataFrame({"text": [text]}))
    assert scores[0] == pytest.approx(expected)


def test_keyword_scores_are_between_0_and_1_with_one_per_row():
    df = pd.DataFrame({"text": ["transcript gpa", "hello", "grade credits gpa"]})
    scores = KeywordBaseline().fit(df).predict_proba(df)
    assert scores.shape == (3,)
    assert np.all((scores >= 0) & (scores <= 1))


def test_keyword_without_a_text_column_says_what_to_do():
    with pytest.raises(ValueError, match="ocr.add_text"):
        KeywordBaseline().predict_proba(pd.DataFrame({"path": ["x.png"]}))
