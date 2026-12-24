"""One definition of every metric, used by the dashboard and by Sahabat-AI's summaries.

The key idea: a topic's rate is its share of *all* reviews. The topics then add
up to the negative share, so their changes explain its change exactly. And a
change only counts when it's bigger than what chance alone would produce.
"""

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from vidio_reviews.periods import FIRST_LABELED_DAY, Period

TOPICS = {t["key"]: t for t in json.loads((Path(__file__).parent / "topics.json").read_text("utf-8"))}
DETAIL_LABELS = {
    (topic, d["key"]): d["label"]
    for topic, details in json.loads((Path(__file__).parent / "details.json").read_text("utf-8")).items()
    for d in details["choices"]
}
TOPIC_LABELS = {key: t["label"] for key, t in TOPICS.items()}


def frame(reviews: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Reviews with their Jakarta day and labels, as the dashboard loads them."""
    day = (reviews["created_at"] + pd.Timedelta(hours=7)).dt.normalize()
    named = labels[["review_id", "topic", "topic2", "topic3", "sentiment", "detail"]]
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


CLEAR = 1.96  # standard errors: chance alone goes beyond this about 1 time in 20
SMALLEST = 1.0  # percentage points (pp): with thousands of reviews, tiny changes pass the test but don't matter


@dataclass(frozen=True)
class Rate:
    """A share of all labeled reviews, in percent, next to the period before."""

    name: str
    count: int
    now: float
    before: float | None
    clear: bool  # is the change more than chance?

    @property
    def change(self) -> float | None:
        return None if self.before is None else self.now - self.before


def _rate(name: str, count: int, total: int, count_before: int, total_before: int) -> Rate:
    now = count / total * 100 if total else 0.0
    if not total or not total_before:
        return Rate(name, count, now, None, False)
    before = count_before / total_before * 100
    pooled = (count + count_before) / (total + total_before)
    error = math.sqrt(pooled * (1 - pooled) * (1 / total + 1 / total_before)) * 100
    return Rate(name, count, now, before, bool(error) and abs(now - before) >= max(CLEAR * error, SMALLEST))


@dataclass(frozen=True)
class Comparison:
    """A period (or release) next to the one before it."""

    period: Period | None
    before: Period | None
    reviews: int
    reviews_before: int
    stars: float
    stars_before: float | None
    stars_clear: bool
    negative: Rate
    topics: tuple[Rate, ...]  # biggest first; they add up to `negative`
    unusual: pd.DataFrame
    details: dict[str, tuple[Rate, ...]]  # what exactly is wrong per topic, biggest first; they add up to the topic

    @property
    def verdict(self) -> str:
        """"better", "worse", "same" (no clear change) or "none" (nothing to compare with)."""
        if self.negative.before is None:
            return "none"
        if not self.negative.clear:
            return "same"
        return "better" if self.negative.change < 0 else "worse"

    def movers(self) -> list[Rate]:
        """Topics that clearly changed, biggest change first. "Other" says nothing, so it's left out."""
        clear = [t for t in self.topics if t.clear and t.name != "other"]
        return sorted(clear, key=lambda t: -abs(t.change))


def _stars_clear(now: pd.Series, before: pd.Series) -> bool:
    if len(now) < 2 or len(before) < 2:
        return False
    error = math.sqrt(now.var() / len(now) + before.var() / len(before))
    return bool(error) and abs(now.mean() - before.mean()) >= CLEAR * error


def compare(df: pd.DataFrame, now: Period, before: Period | None) -> Comparison | None:
    current = within(df, now)
    if current.empty:
        return None
    earlier = within(df, before) if before else current.iloc[:0]
    return compare_groups(current, earlier, now, before if len(earlier) else None, unusual_days(df, now.start, now.end))


def compare_groups(
    current: pd.DataFrame, earlier: pd.DataFrame, now: Period | None, before: Period | None, unusual: pd.DataFrame
) -> Comparison:
    """Also works for two app releases, which have no periods."""
    bad, bad_before = negative(current), negative(earlier)
    total, total_before = int(current["sentiment"].notna().sum()), int(earlier["sentiment"].notna().sum())
    counts, counts_before = topic_counts(bad, False), topic_counts(bad_before, False)
    topics = [_rate(t, int(counts[t]), total, int(counts_before[t]), total_before) for t in TOPICS]
    exact, exact_before = (b.groupby(["topic", "detail"]).size() for b in (bad, bad_before))
    details = {t: [] for t in TOPICS}
    for topic, detail in DETAIL_LABELS:
        if count := int(exact.get((topic, detail), 0)):
            details[topic].append(_rate(detail, count, total, int(exact_before.get((topic, detail), 0)), total_before))
    return Comparison(
        period=now,
        before=before,
        reviews=len(current),
        reviews_before=len(earlier),
        stars=float(current["score"].mean()),
        stars_before=float(earlier["score"].mean()) if len(earlier) else None,
        stars_clear=_stars_clear(current["score"], earlier["score"]),
        negative=_rate("negative", len(bad), total, len(bad_before), total_before),
        topics=tuple(sorted(topics, key=lambda t: -t.count)),
        unusual=unusual,
        details={t: tuple(sorted(found, key=lambda d: -d.count)) for t, found in details.items()},
    )


@dataclass(frozen=True)
class Number:
    """A number as written, and what the words around it must agree with."""

    text: str
    kind: str  # "negative", "topic", "day" (negative reviews on one day) or "other"
    up: bool | None = None  # for changes: did it go up?
    topic: str | None = None  # label of the topic it belongs to
    past: bool = False  # is it from the period before?

    @property
    def unit(self) -> str:
        """What has to follow it in a text."""
        return " pp" if self.up is not None else "%" if self.kind in ("negative", "topic") else ""


@dataclass(frozen=True)
class Fact:
    sentence: str
    numbers: tuple[Number, ...]


def overall(c: Comparison) -> Fact:
    """How negative the period was, and whether that changed."""
    share = f"{c.negative.now:.2f}"
    numbers = [Number(share, "negative")]
    if c.negative.before is None:
        text = f"{share}% of {c.reviews:,} reviews were negative."
        numbers.append(Number(f"{c.reviews:,}", "other"))
    else:
        change, was = f"{abs(c.negative.change):.2f}", f"{c.negative.before:.2f}"
        up = c.negative.change > 0
        numbers += [Number(was, "negative", past=True), Number(change, "other", up)]
        moved = f"{'up' if up else 'down'} {change} pp from {was}% {c.before.when}"
        verdict = {"better": "Better", "worse": "Worse", "same": "No clear change"}[c.verdict]
        text = f"{verdict}: {share}% of reviews were negative, {moved}."
        if not c.negative.clear:
            text += f" With {c.reviews:,} reviews, that is within the normal ups and downs."
            numbers.append(Number(f"{c.reviews:,}", "other"))
    return Fact(text, tuple(numbers))


IN_WORDS = {2: "two", 3: "three", 4: "four"}
UNITS = {"Daily": "days", "Weekly": "weeks", "Monthly": "months", "Quarterly": "quarters", "Yearly": "years"}


def direction(df: pd.DataFrame, periods: list[Period], now: Period) -> Rate | None:
    """The negative share of the last few periods against the few before them. `count` is how many."""
    at = periods.index(now) + 1
    few = min(4, at // 2)
    if few < 2:
        return None
    recent, earlier = periods[at - few : at], periods[at - 2 * few : at - few]
    days = df["day"]
    late = df[days.between(pd.Timestamp(recent[0].start), pd.Timestamp(recent[-1].end)) & df["sentiment"].notna()]
    early = df[days.between(pd.Timestamp(earlier[0].start), pd.Timestamp(earlier[-1].end)) & df["sentiment"].notna()]
    if late.empty or early.empty:
        return None
    rate = _rate("trend", len(negative(late)), len(late), len(negative(early)), len(early))
    return Rate("trend", few, rate.now, rate.before, rate.clear)


def trend_fact(rate: Rate | None, grain: str) -> Fact:
    if rate is None:
        return Fact("There isn't enough history yet to see a trend.", ())
    few, unit = IN_WORDS[rate.count], UNITS[grain]
    now, was, change, up = f"{rate.now:.2f}", f"{rate.before:.2f}", f"{abs(rate.change):.2f}", rate.change > 0
    if rate.clear:
        text = f"Yes, negative reviews are {'rising' if up else 'falling'}: {now}% over the last {few} {unit}, {'up' if up else 'down'} {change} pp from {was}% in the {few} before."
        return Fact(text, (Number(now, "negative"), Number(was, "negative"), Number(change, "other", up)))
    if abs(rate.change) < SMALLEST:
        text = f"No, negative reviews are steady: {now}% over the last {few} {unit}, and {was}% in the {few} before."
    else:
        text = f"No clear trend: {now}% of reviews were negative over the last {few} {unit}, and {was}% in the {few} before. That could be chance."
    return Fact(text, (Number(now, "negative"), Number(was, "negative")))


def facts(c: Comparison) -> list[Fact]:
    """What was behind it: complaints that clearly changed, the biggest one, and days that stood out."""
    found = []

    def rate(t: Rate) -> tuple[str, Number]:
        return f"{t.now:.2f}%", Number(f"{t.now:.2f}", "topic", topic=TOPIC_LABELS[t.name])

    movers = c.movers()[:4]
    for up, way in ((True, "more"), (False, "fewer")):
        parts, numbers = [], []
        for t in (t for t in movers if (t.change > 0) == up):
            label, change = TOPIC_LABELS[t.name], f"{abs(t.change):.2f}"
            value, number = rate(t)
            parts.append(f"{label} ({value} of reviews, {'up' if up else 'down'} {change} pp)")
            # The share before isn't in the sentence, but a text that works it out is right.
            numbers += [number, Number(change, "topic", up, label), Number(f"{t.before:.2f}", "topic", topic=label, past=True)]
        if parts:
            listed = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
            found.append(Fact(f"Clearly {way} people complained about {listed}.", tuple(numbers)))
    top = next((t for t in c.topics if t.name != "other" and t.count), None)
    if top and top not in movers:
        value, number = rate(top)
        found.append(Fact(f"The biggest complaint was {TOPIC_LABELS[top.name]}, in {value} of reviews.", (number,)))
    if c.before and not movers:
        found.append(Fact("No single complaint clearly grew or shrank.", ()))
    if len(c.unusual) and c.period.grain != "Daily":
        worst = c.unusual.loc[c.unusual["negative"].idxmax()]
        many, usual, day = f"{worst['negative']}", f"{worst['usual']:.2f}", f"{worst['day'].day} {worst['day']:%b}"
        numbers = [Number(many, "day"), Number(usual, "day"), Number(str(worst["day"].day), "other")]
        text = f"{day} stood out, with {many} negative reviews instead of the usual {usual}."
        if len(c.unusual) > 1:
            text = f"{len(c.unusual)} days stood out. The worst was {day}, with {many} negative reviews instead of the usual {usual}."
            numbers.append(Number(str(len(c.unusual)), "other"))
        found.append(Fact(text, tuple(numbers)))
    return found
