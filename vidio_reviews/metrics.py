"""One definition of every metric, used by the dashboard and by Sahabat-AI's summaries.

`facts` turns a period into sentences with their numbers. The page falls back on
these sentences, and Sahabat-AI may only use numbers that appear in them.
"""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from vidio_reviews.periods import FIRST_LABELED_DAY, Period

TOPICS = {t["key"]: t for t in json.loads((Path(__file__).parent / "topics.json").read_text("utf-8"))}
TOPIC_LABELS = {key: t["label"] for key, t in TOPICS.items()}
FEW = 30  # with fewer negative reviews than this, shares jump around too much to compare


def frame(reviews: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Reviews with their Jakarta day and labels, as the dashboard loads them."""
    day = (reviews["created_at"] + pd.Timedelta(hours=7)).dt.normalize()
    named = labels[["review_id", "topic", "topic2", "topic3", "sentiment"]]
    return reviews.assign(day=day, content=reviews["content"].fillna("")).merge(named, on="review_id", how="left")


def within(df: pd.DataFrame, period: Period) -> pd.DataFrame:
    return df[df["day"].between(pd.Timestamp(period.start), pd.Timestamp(period.end))]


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


@dataclass(frozen=True)
class Number:
    """A number as written, and what the words around it must agree with."""

    text: str
    kind: str  # "reviews", "stars", "negative", "topic" or "other"
    up: bool | None = None  # for changes: did it go up?
    topic: str | None = None  # label of the topic it belongs to


@dataclass(frozen=True)
class Fact:
    sentence: str
    numbers: tuple[Number, ...]


def _change(change: float, up: str, down: str) -> tuple[str, str, bool] | None:
    """('up', '0.27', True), or None if it rounds to nothing."""
    if pd.isna(change) or round(abs(change), 2) == 0:
        return None
    return (up if change > 0 else down), f"{abs(change):.2f}", change > 0


def facts(df: pd.DataFrame, now: Period, before: Period | None) -> list[Fact]:
    current = within(df, now)
    if current.empty:
        return []
    earlier = within(df, before) if before else current.iloc[:0]
    than = before.compared_name if before else ""
    found = []

    count, stars = f"{len(current):,}", f"{current['score'].mean():.2f}"
    text, numbers = f"People wrote {count} review{'s' if len(current) != 1 else ''}", [Number(count, "reviews")]
    if len(earlier):
        if change := _change((len(current) / len(earlier) - 1) * 100, "more", "fewer"):
            text += f", {change[1]}% {change[0]} than {than}"
            numbers.append(Number(change[1], "other", change[2]))
        else:
            text += f", the same as {than}"
    text += f", and gave {stars} stars on average"
    numbers.append(Number(stars, "stars"))
    if len(earlier):
        if change := _change(current["score"].mean() - earlier["score"].mean(), "up", "down"):
            text += f" ({change[0]} {change[1]})"
            numbers.append(Number(change[1], "other", change[2]))
        else:
            text += " (no change)"
    found.append(Fact(text + ".", tuple(numbers)))

    bad, bad_before, share = negative(current), negative(earlier), negative_share(current)
    if pd.notna(share):
        text, numbers = f"{share:.2f}% of the reviews were negative", [Number(f"{share:.2f}", "negative")]
        if len(earlier) and (change := _change(share - negative_share(earlier), "up", "down")):
            text += f", {change[0]} {change[1]} points"
            numbers.append(Number(change[1], "other", change[2]))
        found.append(Fact(text + ".", tuple(numbers)))

    if len(bad):
        shares = topic_counts(bad, every_mention=False) / len(bad) * 100
        top = shares.drop("other").sort_values(ascending=False, kind="stable")
        named = [(TOPIC_LABELS[t], f"{v:.2f}") for t, v in top.items() if v > 0][:2]
        numbers = tuple(Number(v, "topic", topic=t) for t, v in named)
        if len(named) == 2 and top.iloc[0] == top.iloc[1]:
            text = f"The biggest complaints were {named[0][0]} and {named[1][0]} ({named[0][1]}% of negative reviews each)."
            numbers = (Number(named[0][1], "negative"),)
        elif named:
            text = f"The biggest complaint was {named[0][0]} ({named[0][1]}% of negative reviews)"
            text += f", then {named[1][0]} ({named[1][1]}%)." if len(named) == 2 else "."
        if named:
            found.append(Fact(text, numbers))
        if min(len(bad), len(bad_before)) >= FEW:
            moved = shares - topic_counts(bad_before, every_mention=False) / len(bad_before) * 100
            moved = moved.drop("other").sort_values(kind="stable")
            if moved.iloc[-1] >= 3:
                label, value = TOPIC_LABELS[moved.index[-1]], f"{moved.iloc[-1]:.2f}"
                found.append(Fact(f"{label} grew the most, up {value} points.", (Number(value, "topic", True, label),)))

    if now.grain != "Daily":
        unusual = unusual_days(df, now.start, now.end)
        if len(unusual):
            worst = unusual.loc[unusual["negative"].idxmax()]
            many, usual = f"{worst['negative']}", f"{worst['usual']:.2f}"
            day = f"{worst['day'].day} {worst['day']:%b}"
            text = f"There were {len(unusual)} unusual days, the worst being {day}" if len(unusual) > 1 else f"{day} was an unusual day"
            numbers = [Number(many, "other"), Number(usual, "other"), Number(str(worst["day"].day), "other")]
            if len(unusual) > 1:
                numbers.append(Number(str(len(unusual)), "other"))
            found.append(Fact(f"{text}, with {many} negative reviews instead of about {usual}.", tuple(numbers)))
    return found
