"""Everything the pages show: loading, time windows and calculations.

All dates are Jakarta days, and only full days are used.
"""

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

from vidio_reviews.store import DATA_DIR

FIRST_LABELED_DAY = date(2023, 1, 1)
# Google Play shows a review about 24 hours after it is written, so a scrape can
# only complete the day before yesterday.
DELAY_DAYS = 2

TOPICS = {
    t["key"]: t for t in json.loads((Path(DATA_DIR).parent / "vidio_reviews" / "topics.json").read_text("utf-8"))
}
TOPIC_LABELS = {key: t["label"] for key, t in TOPICS.items()}
SENTIMENTS = {"positive": "Positive", "neutral": "Neutral", "negative": "Negative"}

# Length and size of each point, in days. Lengths are whole multiples of the
# step, so the last point is never a partial week or month.
PERIODS = {"4 weeks": (28, 1), "3 months": (91, 7), "12 months": (364, 28), "Since 2023": (None, 28)}
DEFAULT_PERIOD = "12 months"


@dataclass(frozen=True)
class Window:
    start: date
    end: date
    step: int
    has_previous: bool

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    @property
    def previous(self) -> "Window":
        return Window(self.start - timedelta(self.days), self.start - timedelta(1), self.step, False)

    @property
    def step_name(self) -> str:
        return {1: "day", 7: "week", 28: "4 weeks"}[self.step]


def data_version() -> str:
    """Changes when a data file changes, so new data shows up without a restart."""
    files = sorted(DATA_DIR.rglob("*.parquet"))
    return str(hash(tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)))


@st.cache_data(max_entries=2, show_spinner=False)
def app_stats(version: str) -> dict:
    return pd.read_parquet(DATA_DIR / "app_stats.parquet").iloc[-1].to_dict()


def last_full_day(version: str) -> date:
    return date.fromisoformat(app_stats(version)["date"]) - timedelta(DELAY_DAYS)


@st.cache_data(max_entries=2, show_spinner="Loading reviews")
def load_reviews(version: str, end: date) -> pd.DataFrame:
    """Reviews since 2023 with their labels. Very short reviews have no labels."""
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


@st.cache_data(max_entries=2, show_spinner=False)
def rating_history(version: str, end: date) -> pd.DataFrame:
    """Average rating of written reviews for every full month since 2015."""
    return duckdb.execute(
        """
        select date_trunc('month', created_at + interval 7 hour) as month, avg(score) as rating, count(*) as reviews
        from read_parquet($reviews)
        where created_at + interval 7 hour < date_trunc('month', $end::date + interval 1 day)
        group by 1 having count(*) >= 30 order by 1
        """,
        {"reviews": _files("reviews"), "end": end},
    ).df()


def _files(kind: str) -> list[str]:
    # The exact pattern skips copies such as "2026-01 2.parquet" made by file sync.
    return [str(f) for f in sorted((DATA_DIR / kind).glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].parquet"))]


def make_window(period: str, end: date) -> Window:
    length, step = PERIODS[period]
    if length is None:
        length = ((end - FIRST_LABELED_DAY).days + 1) // step * step
    start = end - timedelta(length - 1)
    return Window(start, end, step, start - timedelta(length) >= FIRST_LABELED_DAY)


def within(df: pd.DataFrame, window: Window) -> pd.DataFrame:
    return df[df["day"].between(pd.Timestamp(window.start), pd.Timestamp(window.end))]


def points(window: Window) -> pd.DatetimeIndex:
    """First day of every point in the window."""
    return pd.date_range(window.start, window.end, freq=f"{window.step}D")


def point_of(df: pd.DataFrame, window: Window) -> pd.Series:
    start = pd.Timestamp(window.start)
    return start + pd.to_timedelta((df["day"] - start).dt.days // window.step * window.step, unit="D")


def sentiment_over_time(df: pd.DataFrame, window: Window) -> pd.DataFrame:
    labeled = df[df["sentiment"].notna()]
    table = pd.crosstab(point_of(labeled, window), labeled["sentiment"])
    return table.reindex(index=points(window), columns=list(SENTIMENTS), fill_value=0)


def mean_over_time(df: pd.DataFrame, window: Window, column: str) -> pd.Series:
    return df.groupby(point_of(df, window))[column].mean().reindex(points(window))


def count_over_time(df: pd.DataFrame, window: Window) -> pd.Series:
    return df.groupby(point_of(df, window)).size().reindex(points(window), fill_value=0)


def negative(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["sentiment"] == "negative"]


def mentions(df: pd.DataFrame) -> pd.DataFrame:
    """One row per review and topic it mentions, with the review's point in time."""
    keep = [c for c in df.columns if c not in ("topic", "topic2", "topic3")]
    long = df.melt(id_vars=keep, value_vars=["topic", "topic2", "topic3"], value_name="mentioned")
    return long.dropna(subset="mentioned").drop(columns="variable").rename(columns={"mentioned": "topic"})


def topic_counts(df: pd.DataFrame, every_mention: bool) -> pd.Series:
    source = mentions(df) if every_mention else df
    return source["topic"].value_counts().reindex(list(TOPICS), fill_value=0)


def mentioned_with(df: pd.DataFrame, topic: str) -> pd.Series:
    """How often other topics appear in reviews that mention `topic`."""
    named = df[["topic", "topic2", "topic3"]]
    counts = named[named.eq(topic).any(axis=1)].stack().value_counts()
    return counts.drop(topic, errors="ignore")


def unusual_days(df: pd.DataFrame, window: Window) -> pd.DataFrame:
    """Days with far more negative reviews than the eight weeks before them."""
    bad = negative(df)
    daily = bad.groupby("day").size()
    daily = daily.reindex(pd.date_range(FIRST_LABELED_DAY, window.end), fill_value=0)
    before = daily.shift(1).rolling(56, min_periods=28)
    usual = before.median()
    spread = before.quantile(0.75) - before.quantile(0.25)
    limit = pd.concat([usual * 2, usual + 3 * spread.clip(lower=2)], axis=1).max(axis=1)
    found = daily[(daily > limit) & (daily.index >= pd.Timestamp(window.start))]
    rows = []
    for day, count in found.items():
        top = bad.loc[bad["day"] == day, "topic"].value_counts()
        rows.append(
            {
                "day": day,
                "negative": int(count),
                "usual": float(usual[day]),
                "topic": top.index[0],
                "topic_share": top.iloc[0] / count,
            }
        )
    table = pd.DataFrame(rows, columns=["day", "negative", "usual", "topic", "topic_share"])
    return table.sort_values("day", ascending=False).reset_index(drop=True)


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
