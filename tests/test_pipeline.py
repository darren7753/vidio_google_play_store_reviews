import time
from datetime import datetime

import pandas as pd
import pytest

from vidio_reviews import scrape, store


def frame(*rows):
    base = {"content": "bagus", "score": 5, "thumbs_up": 0, "app_version": None, "replied_at": None}
    return pd.DataFrame([{**base, **row} for row in rows])


def raw(review_id, at, **extra):
    return {
        "reviewId": review_id, "userName": "Someone", "userImage": "https://photo", "content": "ok",
        "score": 3, "thumbsUpCount": 0, "reviewCreatedVersion": None, "at": at,
        "replyContent": "Hai Kak Someone", "repliedAt": None, **extra,
    }


def test_edit_moves_review_to_its_new_month(tmp_path):
    store.upsert_reviews(frame({"review_id": "a", "created_at": datetime(2026, 1, 5)}), tmp_path)
    result = store.upsert_reviews(
        frame({"review_id": "a", "created_at": datetime(2026, 2, 5), "score": 1}), tmp_path
    )
    saved = store.load_reviews(tmp_path)
    assert result["added"] == 0
    assert saved["score"].tolist() == [1]
    assert [f.name for f in (tmp_path / "reviews").iterdir()] == ["2026-02.parquet"]


def test_unchanged_data_writes_nothing(tmp_path):
    rows = frame(
        {"review_id": "a", "created_at": datetime(2026, 1, 5)},
        {"review_id": "b", "created_at": datetime(2026, 1, 5), "replied_at": datetime(2026, 1, 6)},
    )
    assert store.upsert_reviews(rows, tmp_path)["months_written"] == 1
    assert store.upsert_reviews(rows, tmp_path)["months_written"] == 0


def test_synced_copies_are_ignored(tmp_path):
    store.upsert_reviews(frame({"review_id": "a", "created_at": datetime(2026, 1, 5)}), tmp_path)
    folder = tmp_path / "reviews"
    (folder / "2026-01 2.parquet").write_bytes((folder / "2026-01.parquet").read_bytes())
    assert len(store.load_reviews(tmp_path)) == 1


def test_new_review_only_touches_its_month_and_keeps_deleted_ones(tmp_path):
    store.upsert_reviews(frame({"review_id": "a", "created_at": datetime(2026, 1, 5)}), tmp_path)
    result = store.upsert_reviews(
        frame({"review_id": "b", "created_at": datetime(2026, 2, 5)}), tmp_path
    )
    assert result == {"total": 2, "added": 1, "months_written": 1}


@pytest.mark.parametrize("zone,hour", [("Asia/Jakarta", 2), ("UTC", 9)])
def test_times_are_utc_on_any_machine_and_names_are_dropped(monkeypatch, zone, hour):
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        df = scrape.to_frame([raw("a", datetime(2026, 1, 5, 9))])
    finally:
        monkeypatch.undo()
        time.tzset()
    assert df["created_at"][0] == datetime(2026, 1, 5, hour)
    assert set(df.columns) == set(store.REVIEW_TYPES)
    assert "Someone" not in df.to_json()


def test_truncated_scrape_raises(monkeypatch):
    page = [raw("a", datetime(2026, 1, 5))]
    monkeypatch.setattr(scrape, "reviews", lambda *a, **k: (page, "token"))
    with pytest.raises(scrape.IncompleteScrape):
        scrape.fetch_reviews(since=datetime(2025, 1, 1))
