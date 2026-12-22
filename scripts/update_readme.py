"""Refresh the numbers and the weekly summary in README.md from the data.

    uv run python -m scripts.update_readme

The daily workflow runs this after labeling, so the README never goes stale. Each
refreshed part sits between <!-- name --> and <!-- /name --> in README.md.
"""

import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from vidio_reviews import metrics, store, summaries
from vidio_reviews.periods import Period, all_periods, compared_with, last_full_day

README = Path(__file__).resolve().parent.parent / "README.md"
DASHBOARD = "https://vidioreviews.streamlit.app/"
NOTE = (
    "> [!NOTE]\n"
    "> {who} Its numbers are checked against the data; the rest is what reviewers said, not proven facts. "
    f"The text is rewritten every night. [The dashboard]({DASHBOARD}) has every day, week, month, quarter "
    "and year since 2023."
)
BY_AI = "Written by Sahabat-AI, so it can make mistakes."
BY_CODE = "Sahabat-AI hasn't written this week's summary yet, so this one is worked out from the numbers."


def _day(day: date, year: bool = False) -> str:
    return f"{day.day} {day:%b}" + (f" {day.year}" if year else "")


def week_title(week: Period, before: Period | None) -> str:
    title = f"Week {week.start.isocalendar().week}, {_day(week.start)} – {_day(week.end, year=True)}"
    return f"{title}, compared with {before.name}" if before else title


def markdown_safe(text: str) -> str:
    """Review quotes can hold characters GitHub would read as formatting or math."""
    return re.sub(r"([\\`*_$<>\[\]|])", r"\\\1", text)


def highlight(text: str) -> str:
    """Bold the shares and topics, as the dashboard does."""
    text = re.sub(r"(?<![\w.])([+-]?\d[\d,]*\.\d+ ?(?:%|pp\b))", r"**\1**", text)
    for label in metrics.TOPIC_LABELS.values():
        if label != "Other":
            text = text.replace(markdown_safe(label), f"**{markdown_safe(label)}**", 1)
    return text


def summary_block(df: pd.DataFrame, done: pd.DataFrame, end: date) -> str:
    """The latest full week, in Sahabat-AI's words when it has written them."""
    weeks = all_periods("Weekly", end)
    full = [w for w in weeks if not w.so_far]
    latest = full[-1]
    shown = summaries.show(done, df, weeks, latest)
    who = BY_AI if shown.by_ai else BY_CODE
    lines = [f"**{week_title(latest, compared_with(weeks, latest))}**", ""]
    lines += [f"- **{question}** {highlight(markdown_safe(answer))}" for question, answer in shown.answers]
    return "\n".join(lines + ["", NOTE.format(who=who)])


def numbers(reviews: pd.DataFrame, stats: pd.DataFrame, end: date) -> dict[str, str]:
    day = (reviews["created_at"] + pd.Timedelta(hours=7)).dt.date
    year = reviews[(day > end - timedelta(days=365)) & (day <= end)]
    size = sum(f.stat().st_size for f in (store.DATA_DIR / "reviews").glob("*.parquet"))
    return {
        "reviews": f"{len(reviews) // 1000 * 1000:,}",
        "store-rating": f"{stats['rating'].iloc[-1]:.2f} stars",
        "written-rating": f"{year['score'].mean():.2f}",
        "size": f"{size / 1e6:.0f} MB",
    }


def fill(readme: str, parts: dict[str, str]) -> str:
    for name, value in parts.items():
        pattern = re.compile(rf"(<!-- {name} -->)(.*?)(<!-- /{name} -->)", re.S)
        found = len(pattern.findall(readme))
        if not found:
            raise ValueError(f"README.md has no <!-- {name} --> part")
        block = "\n" in value
        readme = pattern.sub(lambda m: m[1] + ("\n" + value + "\n" if block else value) + m[3], readme)
    return readme


def main() -> None:
    reviews, stats = store.load_reviews(), pd.read_parquet(store.DATA_DIR / "app_stats.parquet")
    end = last_full_day(stats["date"].iloc[-1])
    df = metrics.frame(reviews, store.load_labels())
    df = df[df["day"].dt.date <= end]
    parts = numbers(reviews, stats, end) | {"summary": summary_block(df, store.load_summaries(), end)}
    old = README.read_text()
    new = fill(old, parts)
    README.write_text(new)
    print("README updated" if new != old else "README already current")


if __name__ == "__main__":
    main()
