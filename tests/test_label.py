import math
import string
from datetime import datetime

import pandas as pd
import pytest

from vidio_reviews import label, store


def reviews(*rows):
    return pd.DataFrame(rows, columns=["review_id", "content", "created_at"])


def done(review_id, text, labeler=label.LABELER):
    return {
        "review_id": review_id, "created_at": datetime(2026, 1, 1), "content_hash": label.content_hash(text),
        "labeler": labeler, "topic": "ads", "topic_conf": 0.9, "sentiment": "negative", "sentiment_conf": 0.9,
        "topic2": None, "topic2_conf": None, "topic3": None, "topic3_conf": None, "detail": "many", "detail_conf": 0.9,
    }


def test_pending_finds_new_edited_and_outdated_only():
    data = reviews(
        ("same", "iklan terlalu banyak", datetime(2026, 1, 1)),
        ("edited", "sekarang sudah lancar", datetime(2026, 1, 2)),
        ("outdated", "iklan terus menerus", datetime(2026, 1, 3)),
        ("new", "tidak bisa login", datetime(2026, 1, 4)),
        ("short", "bagus sekali", datetime(2026, 1, 5)),
        ("old", "tidak bisa dibuka", datetime(2022, 12, 31, 16)),
        ("blank", None, datetime(2026, 1, 6)),
    )
    labels = pd.DataFrame(
        [done("same", "iklan terlalu banyak"), done("edited", "macet terus"),
         done("outdated", "iklan terus menerus", labeler="older")]
    )
    assert label.pending(data, labels)["review_id"].tolist() == ["short", "new", "outdated", "edited"]


def top(asked, **chances):
    """The model's answer, given as the chance of each option (or of a token that isn't one)."""
    letters = dict(zip((o["key"] for o in label.QUESTIONS[asked][1]), string.ascii_uppercase))
    return [{"token": letters.get(k, k), "logprob": math.log(p)} for k, p in chances.items()]


def test_pick_normalizes_over_valid_letters_only():
    assert label.pick("topic", top("topic", The=0.5, payment=0.3, login=0.1, Z=0.1)) == ("payment", 0.75)
    with pytest.raises(ValueError):
        label.pick("sentiment", [{"token": "Z", "logprob": 0.0}])


def test_choices_that_mean_the_same_count_together():
    assert label.pick("sentiment", top("sentiment", mixed=0.3, question=0.2, none=0.1, negative=0.4)) == ("neutral", 0.6)
    assert label.pick("topic", top("topic", feature=0.3, unclear=0.3, ads=0.4)) == ("other", 0.6)


def test_examples_use_existing_choices():
    for question, (_, options, examples) in label.QUESTIONS.items():
        assert {answer for _, answer, *_ in examples} <= {o["key"] for o in options}, question
        assert len(options) == len({o["key"] for o in options}) <= 26


def test_labels_round_trip_and_relabel(tmp_path):
    store.upsert_labels(pd.DataFrame([done("a", "x y z")]), tmp_path)
    result = store.upsert_labels(pd.DataFrame([done("a", "x y z") | {"topic": "login"}]), tmp_path)
    assert result["added"] == 0
    assert store.load_labels(tmp_path)["topic"].tolist() == ["login"]


def test_extra_topics_stop_at_none_and_never_repeat(monkeypatch):
    labeler = label.Labeler(build="mac")

    def answers(*extras, sentiment="negative"):
        queue, seen = list(extras), []

        def ask(question, review, worker, chosen=()):
            if question != "extra":
                return {"topic": ("crash", 0.9), "sentiment": (sentiment, 1.0), "detail:crash": ("errors", 0.8)}[question]
            seen.append(chosen)
            return queue.pop(0)

        monkeypatch.setattr(labeler, "_ask", ask)
        *_, detail, sure = row = labeler._label_one("x", 0)
        assert (detail, sure) == (("errors", 0.8) if sentiment == "negative" else (None, None))
        return row[4:8], seen

    assert answers(("none", 0.8)) == ((None, None, None, None), [("crash",)])
    assert answers(("none", 0.8), sentiment="positive") == ((None, None, None, None), [("crash",)])
    assert answers(("ads", 0.6)) == ((None, None, None, None), [("crash",)])
    assert answers(("ads", 0.9), ("payment", 0.8)) == (("ads", 0.9, "payment", 0.8), [("crash",), ("crash", "ads")])


def test_pick_skips_chosen_topics():
    assert label.pick("extra", top("extra", payment=0.6, ads=0.3), exclude=("payment", "other")) == ("ads", 1.0)


def test_labels_without_extra_topics_still_load(tmp_path):
    (tmp_path / "labels").mkdir()
    old = pd.DataFrame([done("a", "x y z")]).drop(columns=["topic2", "topic2_conf", "topic3", "topic3_conf", "detail", "detail_conf"])
    old.to_parquet(tmp_path / "labels" / "2026-01.parquet")
    assert store.load_labels(tmp_path)[["topic2", "detail"]].isna().all().all()


def test_the_same_text_is_only_read_once(monkeypatch):
    labeler, read = label.Labeler(build="mac"), []
    monkeypatch.setattr(labeler, "_label_one", lambda text, worker: read.append(text) or ("other", 0.9, "positive", 0.9, *[None] * 6))
    found = labeler.label(reviews(("a", "ok", None), ("b", "bagus", None), ("c", "ok", None)))
    assert sorted(read) == ["bagus", "ok"] and found["review_id"].tolist() == ["a", "b", "c"]
    assert found["content_hash"].tolist() == [label.content_hash(t) for t in ("ok", "bagus", "ok")]
