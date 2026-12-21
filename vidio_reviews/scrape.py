"""Read reviews and listing stats from the Google Play Store."""

from datetime import UTC, datetime, timedelta, timezone

import pandas as pd
from google_play_scraper import Sort, app, reviews

APP_ID = "com.vidio.android"
LOCALE = {"lang": "id", "country": "id"}
PAGE_SIZE = 1000
JAKARTA = timezone(timedelta(hours=7))


class IncompleteScrape(RuntimeError):
    """Google stopped returning reviews before we reached the requested date."""


def _utc(value: datetime | None) -> datetime | None:
    # The library returns naive datetimes in the machine's own time zone.
    return value.astimezone(UTC).replace(tzinfo=None) if value else None


def to_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review_id": r["reviewId"],
            "content": r["content"],
            "score": r["score"],
            "thumbs_up": r["thumbsUpCount"],
            "app_version": r["reviewCreatedVersion"],
            "created_at": _utc(r["at"]),
            "replied_at": _utc(r["repliedAt"]),
        }
        for r in rows
    )


def fetch_reviews(since: datetime, min_count: int = 0) -> pd.DataFrame:
    """Fetch newest-first until both `since` (UTC) and `min_count` are reached.

    Raises instead of returning a partial result: saving one would leave a
    hole that later runs could not see.
    """
    seen: dict[str, dict] = {}
    token = None
    while True:
        page, token = reviews(
            APP_ID, **LOCALE, sort=Sort.NEWEST, count=PAGE_SIZE, continuation_token=token
        )
        fresh = [r for r in page if r["reviewId"] not in seen]
        if not fresh:
            raise IncompleteScrape(f"Got {len(seen)} reviews but never reached {since}")
        seen.update((r["reviewId"], r) for r in fresh)
        if _utc(fresh[-1]["at"]) <= since and len(seen) >= min_count:
            return to_frame(list(seen.values()))


def fetch_app_stats() -> dict:
    info = app(APP_ID, **LOCALE)
    stars = info["histogram"]
    return {
        "date": datetime.now(JAKARTA).strftime("%Y-%m-%d"),
        "rating": info["score"],
        "ratings": info["ratings"],
        "installs": info["realInstalls"],
        "version": info["version"],
        **{f"stars_{i}": n for i, n in enumerate(stars, start=1)},
    }
