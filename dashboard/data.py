"""Everything the pages show: loading, time windows and calculations.

All dates are Jakarta days, and only full days are used. Weeks are ISO weeks.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

from vidio_reviews import periods, store, summaries
from vidio_reviews.metrics import (  # noqa: F401  the pages use these through this module
    TOPIC_LABELS,
    TOPICS,
    mentions,
    negative,
    negative_share,
    topic_counts,
    unusual_days,
    within,
)
from vidio_reviews.periods import DELAY_DAYS, FIRST_LABELED_DAY, Period, all_periods, compared_with  # noqa: F401
from vidio_reviews.store import DATA_DIR


SENTIMENTS = {"positive": "Positive", "neutral": "Neutral", "negative": "Negative"}

GRAINS = ["Daily", "Weekly", "Quarterly", "Yearly"]
DEFAULT_GRAIN = "Weekly"
RELEASE_DAYS = 365


@dataclass(frozen=True)
class View:
    """The picked period and the one it's compared with."""

    now: Period
    before: Period | None

    @property
    def versus(self) -> str | None:
        return f"vs. {self.before.compared_name}" if self.before else None


def make_view(periods: list[Period], now: Period) -> View:
    return View(now, compared_with(periods, now))


def data_version() -> str:
    """Changes when a data file changes, so new data shows up without a restart."""
    files = sorted(DATA_DIR.rglob("*.parquet"))
    return str(hash(tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)))


@st.cache_data(max_entries=2, show_spinner=False)
def app_stats(version: str) -> dict:
    return pd.read_parquet(DATA_DIR / "app_stats.parquet").iloc[-1].to_dict()


def last_full_day(version: str) -> date:
    return periods.last_full_day(app_stats(version)["date"])


@st.cache_data(max_entries=2, show_spinner=False)
def load_summaries(version: str) -> pd.DataFrame:
    return store.load_summaries()


def summary_of(reviews: pd.DataFrame, view: View, version: str) -> summaries.Shown:
    """Sahabat-AI's summary if its numbers still match the data, otherwise the calculated one."""
    return summaries.show(load_summaries(version), reviews, view.now, view.before)


@st.cache_data(max_entries=2, show_spinner="Loading reviews")
def load_reviews(version: str, end: date) -> pd.DataFrame:
    """Reviews since 2023 with their labels. New ones get theirs in the next daily run."""
    return duckdb.execute(
        r"""
        select
            r.review_id, r.content, r.score, r.thumbs_up,
            r.created_at + interval 7 hour as written_at,
            cast(r.created_at + interval 7 hour as date) as day,
            r.app_version,
            nullif(regexp_extract(r.app_version, '^\d+\.\d+'), '') as release,
            r.replied_at is not null as replied,
            case when r.replied_at >= r.created_at
                 then date_diff('second', r.created_at, r.replied_at) / 3600 end as reply_hours,
            l.topic, l.topic_conf, l.topic2, l.topic3, l.sentiment, l.sentiment_conf
        from read_parquet($reviews) r
        left join read_parquet($labels) l using (review_id)
        where cast(r.created_at + interval 7 hour as date) between $start and $end
        order by r.created_at desc
        """,
        {
            "reviews": _files("reviews"),
            "labels": _files("labels"),
            "start": FIRST_LABELED_DAY,
            "end": end,
        },
    ).df()


def _files(kind: str) -> list[str]:
    # The exact pattern skips copies such as "2026-01 2.parquet" made by file sync.
    return [str(f) for f in sorted((DATA_DIR / kind).glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].parquet"))]


def full_months(end: date) -> pd.DatetimeIndex:
    """First days of every finished month since 2023, for the trends that ignore the picked period."""
    months = pd.date_range(FIRST_LABELED_DAY, end, freq="MS")
    return months[months + pd.offsets.MonthEnd(0) <= pd.Timestamp(end)]


def month_of(df: pd.DataFrame) -> pd.Series:
    return df["day"].dt.to_period("M").dt.start_time


def sentiment_by_month(df: pd.DataFrame, end: date) -> pd.DataFrame:
    table = pd.crosstab(month_of(df), df["sentiment"])
    return table.reindex(index=full_months(end), columns=list(SENTIMENTS), fill_value=0)


def rating_by_month(df: pd.DataFrame, end: date) -> pd.Series:
    return df.groupby(month_of(df))["score"].mean().reindex(full_months(end))


def topic_share_by_month(bad: pd.DataFrame, end: date, every_mention: bool = False) -> pd.DataFrame:
    """Each topic's percent of the negative reviews of a month."""
    source = mentions(bad) if every_mention else bad
    table = pd.crosstab(month_of(source), source["topic"]).reindex(index=full_months(end), columns=list(TOPICS), fill_value=0)
    return table.div(bad.groupby(month_of(bad)).size().reindex(table.index).replace(0, 1), axis=0) * 100


def mentioned_with(df: pd.DataFrame, topic: str) -> pd.Series:
    """How often other topics appear in reviews that mention `topic`."""
    named = df[["topic", "topic2", "topic3"]]
    counts = named[named.eq(topic).any(axis=1)].stack().value_counts()
    return counts.drop(topic, errors="ignore")


def releases(df: pd.DataFrame, min_reviews: int = 30) -> pd.DataFrame:
    """Releases with enough reviews to judge, oldest first."""
    known = df[df["release"].notna()]
    table = known.groupby("release").agg(
        reviews=("score", "size"),
        rating=("score", "mean"),
        first_day=("day", "min"),
        middle=("day", "median"),
        negative=("sentiment", lambda s: (s == "negative").sum() / max(s.notna().sum(), 1)),
    )
    # The middle date orders releases by when people used them. A few phones
    # report old or test versions, which would break an order by first date.
    return table[table["reviews"] >= min_reviews].sort_values("middle").drop(columns="middle")
