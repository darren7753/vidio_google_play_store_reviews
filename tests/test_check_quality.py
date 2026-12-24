import pandas as pd

from scripts import check_quality as q
from vidio_reviews import label


def labeled(*rows):
    """Reviews and labels from (text, stars, topic, sentiment, detail)."""
    df = pd.DataFrame(rows, columns=["content", "score", "topic", "sentiment", "detail"])
    df["review_id"] = [str(i) for i in range(len(df))]
    df["created_at"] = pd.date_range("2026-01-01", periods=len(df), freq="h")
    df["content_hash"] = df["content"].map(label.content_hash)
    return df[["review_id", "content", "score"]], df[["review_id", "created_at", "content_hash", "topic", "sentiment", "detail"]]


GOOD = ("ok", 5, "other", "positive", None)
BAD = ("iklan terus", 1, "ads", "negative", "many")


def test_correct_labels_pass():
    assert q.check_labels(*labeled(*[GOOD, BAD] * 60)) == []


def test_ok_as_neutral_is_found():
    (found,) = q.check_labels(*labeled(*[GOOD] * 10, *[("Ok", 5, "other", "neutral", None)] * 10))
    assert found == "only 50.00% of clearly positive short reviews are positive, for example ['ok']"


def test_one_star_reviews_called_positive_are_found():
    (found,) = q.check_labels(*labeled(*[BAD] * 70, *[("iklan", 1, "ads", "positive", None)] * 50))
    assert found == "41.67% of recent 1-star reviews are positive"


def test_unknown_missing_and_double_labels_are_found():
    reviews, labels = labeled(BAD, GOOD, ("x", 1, "ads", "negative", "black"), ("y", 1, "ads", "negative", None))
    assert q.check_labels(reviews, labels) == ["2 negative reviews don't say what exactly is wrong, or others do"]
    assert "some reviews are labeled twice" in q.check_labels(reviews, pd.concat([labels, labels[:1]]))
    assert "sentiment has missing" in q.check_labels(reviews, labels.assign(sentiment=["negative", None, "negative", "negative"]))[0]


def test_agreement_accepts_every_right_answer_and_skips_empty_ones():
    _, labels = labeled(BAD, GOOD, ("lama", 1, "ads", "negative", "live"), ("z", 1, "crash", "negative", "errors"))
    test_set = pd.DataFrame(
        {"review_id": list("0123"), "topic": ["ads", "other/content", "login", None], "sentiment": ["negative", "neutral", None, None],
         "detail": ["ads:long/many", None, "ads:many", "ads:many"]}
    ).assign(content_hash=labels["content_hash"])  # fmt: skip
    assert q.agreement(labels, test_set) == {"sentiment": 0.5, "topic": 2 / 3, "detail": 0.5}
    edited = labels.assign(content_hash=["new", *labels["content_hash"][1:]])
    assert q.agreement(edited, test_set) == {"sentiment": 0.0, "topic": 0.5, "detail": 0.0}


def test_the_test_set_only_has_existing_answers():
    test_set = pd.read_csv(q.TEST_SET)
    assert test_set["review_id"].is_unique
    assert {a for t in test_set["sentiment"].dropna() for a in t.split("/")} == {"positive", "neutral", "negative"}
    assert {a for t in test_set["topic"].dropna() for a in t.split("/")} == {t["key"] for t in label.TOPICS}
    for topic, answers in (t.split(":") for t in test_set["detail"].dropna()):
        assert set(answers.split("/")) <= {d["key"] for d in label.DETAILS[topic]["choices"]} | {"else"}
