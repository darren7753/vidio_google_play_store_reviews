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
    }


def test_pending_finds_new_edited_and_outdated_only():
    data = reviews(
        ("same", "iklan terlalu banyak", datetime(2026, 1, 1)),
        ("edited", "sekarang sudah lancar", datetime(2026, 1, 2)),
        ("outdated", "iklan terus menerus", datetime(2026, 1, 3)),
        ("new", "tidak bisa login", datetime(2026, 1, 4)),
        ("short", "bagus sekali", datetime(2026, 1, 5)),
        ("old", "tidak bisa dibuka", datetime(2022, 12, 31)),
        ("blank", None, datetime(2026, 1, 6)),
    )
    labels = pd.DataFrame(
        [done("same", "iklan terlalu banyak"), done("edited", "macet terus"),
         done("outdated", "iklan terus menerus", labeler="older")]
    )
    assert label.pending(data, labels)["review_id"].tolist() == ["new", "outdated", "edited"]


def test_pick_normalizes_over_valid_letters_only():
    top = [{"token": t, "logprob": math.log(p)} for t, p in [("The", 0.5), ("B", 0.3), ("A", 0.1), ("Z", 0.1)]]
    assert label.pick("topic", top) == ("payment", 0.75)
    with pytest.raises(ValueError):
        label.pick("sentiment", [{"token": "D", "logprob": 0.0}])


def test_labels_round_trip_and_relabel(tmp_path):
    store.upsert_labels(pd.DataFrame([done("a", "x y z")]), tmp_path)
    result = store.upsert_labels(pd.DataFrame([done("a", "x y z") | {"topic": "login"}]), tmp_path)
    assert result["added"] == 0
    assert store.load_labels(tmp_path)["topic"].tolist() == ["login"]
