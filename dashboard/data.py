"""Everything the pages show: loading, time windows and calculations.

All dates are Jakarta days, and only full days are used. Weeks are ISO weeks.
"""

import json
from dataclasses import dataclass, replace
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

# How each option splits time, and how many periods its charts show.
GRAINS = {"Daily": ("D", 30), "Weekly": ("W-SUN", 13), "Quarterly": ("Q", 8), "Yearly": ("Y", 10)}
DEFAULT_GRAIN = "Weekly"
# These open on the unfinished period, because the last full one can be a year old.
OPENS_SO_FAR = {"Quarterly", "Yearly"}


def _day(day: date) -> str:
    return f"{day.day} {day:%b}"


@dataclass(frozen=True)
class Period:
    """A day, ISO week (Monday to Sunday), quarter or year. `end` is the last day with data."""

    grain: str
    start: date
    end: date
    full_end: date

    @property
    def so_far(self) -> bool:
        return self.end < self.full_end

    @property
    def name(self) -> str:
        """Short, for text and comparisons: 'week 50', 'Q3 2026'."""
        if self.grain == "Daily":
            return f"{_day(self.start)} {self.start.year}"
        if self.grain == "Weekly":
            return f"week {self.start.isocalendar().week}"
        if self.grain == "Quarterly":
            return f"Q{(self.start.month + 2) // 3} {self.start.year}"
        return str(self.start.year)

    @property
    def label(self) -> str:
        """Long, for the picker."""
        if self.grain == "Daily":
            return f"{self.start:%a}, {self.name}"
        if self.grain == "Weekly":
            year, week, _ = self.start.isocalendar()
            text = f"{year}-W{week:02d} ({_day(self.start)} – {_day(self.full_end)})"
        else:
            text = self.name
        return f"{text}, so far" if self.so_far else text

    @property
    def tick(self) -> str:
        """For chart axes."""
        if self.grain == "Daily":
            return _day(self.start)
        if self.grain == "Weekly":
            return f"W{self.start.isocalendar().week}\n{_day(self.start)}"
        return f"{self.name}\nso far" if self.so_far else self.name

    @property
    def title(self) -> str:
        return f"{self.name}, so far" if self.so_far else self.name


@dataclass(frozen=True)
class View:
    """The picked period, what it's compared with, and the periods its charts show."""

    now: Period
    before: Period | None
    trend: tuple[Period, ...]

    @property
    def versus(self) -> str | None:
        if self.before is None:
            return None
        return f"vs. the same days of {self.before.name}" if self.now.so_far else f"vs. {self.before.name}"

    @property
    def index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex([p.start for p in self.trend])

    @property
    def ticks(self) -> list[str]:
        return [p.tick for p in self.trend]

    @property
    def trend_name(self) -> str:
        unit = {"Daily": "days", "Weekly": "weeks", "Quarterly": "quarters", "Yearly": "years"}[self.now.grain]
        return f"{len(self.trend)} {unit} up to {self.now.name}" if len(self.trend) > 1 else self.now.name


def all_periods(grain: str, end: date) -> list[Period]:
    """Every period since 2023, oldest first. Only the last one can be unfinished."""
    first = FIRST_LABELED_DAY
    if grain == "Weekly":  # start on a Monday
        first += timedelta(-first.weekday() % 7)
    found = []
    for p in pd.period_range(first, end, freq=GRAINS[grain][0]):
        full_end = p.end_time.date()
        found.append(Period(grain, p.start_time.date(), min(full_end, end), full_end))
    return found


def default_period(periods: list[Period]) -> Period:
    if periods[-1].so_far and periods[-1].grain not in OPENS_SO_FAR and len(periods) > 1:
        return periods[-2]
    return periods[-1]


def make_view(periods: list[Period], now: Period) -> View:
    at = periods.index(now)
    before = None
    if at:
        before = periods[at - 1]
        if now.so_far:  # compare the same number of days
            before = replace(before, end=min(before.start + (now.end - now.start), before.full_end))
    return View(now, before, tuple(periods[max(0, at + 1 - GRAINS[now.grain][1]) : at + 1]))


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


def within(df: pd.DataFrame, period: Period) -> pd.DataFrame:
    return df[df["day"].between(pd.Timestamp(period.start), pd.Timestamp(period.end))]


def within_trend(df: pd.DataFrame, view: View) -> pd.DataFrame:
    return df[df["day"].between(pd.Timestamp(view.trend[0].start), pd.Timestamp(view.trend[-1].end))]


def point_of(df: pd.DataFrame, view: View) -> pd.Series:
    """First day of the period each review belongs to."""
    return df["day"].dt.to_period(GRAINS[view.now.grain][0]).dt.start_time


def sentiment_over_time(df: pd.DataFrame, view: View) -> pd.DataFrame:
    labeled = df[df["sentiment"].notna()]
    table = pd.crosstab(point_of(labeled, view), labeled["sentiment"])
    return table.reindex(index=view.index, columns=list(SENTIMENTS), fill_value=0)


def mean_over_time(df: pd.DataFrame, view: View, column: str) -> pd.Series:
    return df.groupby(point_of(df, view))[column].mean().reindex(view.index)


def median_over_time(df: pd.DataFrame, view: View, column: str) -> pd.Series:
    return df.groupby(point_of(df, view))[column].median().reindex(view.index)


def count_over_time(df: pd.DataFrame, view: View) -> pd.Series:
    return df.groupby(point_of(df, view)).size().reindex(view.index, fill_value=0)


def negative_share(df: pd.DataFrame) -> float:
    """Percent of labeled reviews that are negative."""
    labeled = df["sentiment"].notna().sum()
    return float((df["sentiment"] == "negative").sum() / labeled * 100) if labeled else float("nan")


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


def unusual_days(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Days with far more negative reviews than the eight weeks before them."""
    bad = negative(df)
    bad = bad[bad["day"] <= pd.Timestamp(end)]
    daily = bad.groupby("day").size()
    daily = daily.reindex(pd.date_range(FIRST_LABELED_DAY, end), fill_value=0)
    before = daily.shift(1).rolling(56, min_periods=28)
    usual = before.median()
    spread = before.quantile(0.75) - before.quantile(0.25)
    limit = pd.concat([usual * 2, usual + 3 * spread.clip(lower=2)], axis=1).max(axis=1)
    found = daily[(daily > limit) & (daily.index >= pd.Timestamp(start))]
    rows = []
    for day, count in found.items():
        # "Other" says nothing about what happened, so name the biggest real topic.
        top = bad.loc[bad["day"] == day, "topic"].value_counts()
        top = top.drop("other", errors="ignore") if len(top) > 1 else top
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
