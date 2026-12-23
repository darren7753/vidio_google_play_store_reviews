import math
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
        "topic2": None, "topic2_conf": None, "topic3": None, "topic3_conf": None,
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


def test_pick_normalizes_over_valid_letters_only():
    top = [{"token": t, "logprob": math.log(p)} for t, p in [("The", 0.5), ("B", 0.3), ("A", 0.1), ("Z", 0.1)]]
    assert label.pick("topic", top) == ("payment", 0.75)
    with pytest.raises(ValueError):
        label.pick("sentiment", [{"token": "E", "logprob": 0.0}])


def test_a_text_without_an_opinion_is_neutral():
    top = [{"token": t, "logprob": math.log(p)} for t, p in [("D", 0.5), ("C", 0.2), ("B", 0.3)]]
    assert label.pick("sentiment", top) == ("neutral", 0.8)


def test_labels_round_trip_and_relabel(tmp_path):
    store.upsert_labels(pd.DataFrame([done("a", "x y z")]), tmp_path)
    result = store.upsert_labels(pd.DataFrame([done("a", "x y z") | {"topic": "login"}]), tmp_path)
    assert result["added"] == 0
    assert store.load_labels(tmp_path)["topic"].tolist() == ["login"]


def test_extra_topics_stop_at_none_and_never_repeat(monkeypatch):
    labeler = label.Labeler(build="mac")

    def answers(*extras):
        queue, seen = list(extras), []

        def ask(question, review, worker, chosen=()):
            if question != "extra":
                return {"topic": ("crash", 0.9), "sentiment": ("negative", 1.0)}[question]
            seen.append(chosen)
            return queue.pop(0)

        monkeypatch.setattr(labeler, "_ask", ask)
        return labeler._label_one("x", 0)[4:], seen

    assert answers(("none", 0.8)) == ((None, None, None, None), [("crash",)])
    assert answers(("ads", 0.6)) == ((None, None, None, None), [("crash",)])
    assert answers(("ads", 0.9), ("payment", 0.7)) == (("ads", 0.9, "payment", 0.7), [("crash",), ("crash", "ads")])


def test_pick_skips_chosen_topics():
    top = [{"token": "B", "logprob": math.log(0.6)}, {"token": "D", "logprob": math.log(0.3)}]
    assert label.pick("extra", top, exclude=("payment", "other")) == ("ads", 1.0)


def test_labels_without_extra_topics_still_load(tmp_path):
    (tmp_path / "labels").mkdir()
    old = pd.DataFrame([done("a", "x y z")]).drop(columns=["topic2", "topic2_conf", "topic3", "topic3_conf"])
    old.to_parquet(tmp_path / "labels" / "2026-01.parquet")
    assert store.load_labels(tmp_path)["topic2"].isna().all()
