"""Refresh the numbers and the summaries in README.md from the data.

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
GRAINS = ("Daily", "Weekly", "Monthly", "Quarterly", "Yearly")  # in the dashboard's order
OPEN = "Weekly"  # the dashboard's default; the others start folded, since a README can't have tabs
NOTE = (
    "> [!NOTE]\n"
    "> Written by Sahabat-AI, so it can make mistakes. Its numbers are checked against the data, and the quotes "
    "are real reviews; the rest is what reviewers said, not proven facts. A period that isn't over yet is marked *so far* and compared with "
    "the same days of the one before. Rewritten every night. "
    f"[The dashboard]({DASHBOARD}) has every period since 2023."
)
BY_CODE = "*Sahabat-AI hasn't written this one yet, so it's worked out from the numbers.*"


def _day(day: date, year: bool = False) -> str:
    return f"{day.day} {day:%b}" + (f" {day.year}" if year else "")


def span(period: Period) -> str:
    """The days a period covers so far: '20 Dec 2026' or '1 Dec – 20 Dec 2026'."""
    if period.start == period.end:
        return _day(period.end, year=True)
    return f"{_day(period.start, year=period.start.year != period.end.year)} – {_day(period.end, year=True)}"


def title(period: Period, before: Period | None) -> str:
    """'Monthly: Dec 2026, so far (1 Dec – 20 Dec 2026), compared with the same days of Nov 2026 (...)', as HTML."""
    name = period.name[0].upper() + period.name[1:]
    text = f"<b>{period.grain}: {name}{', so far' if period.so_far else ''}</b>"
    if period.grain != "Daily":
        text += f" ({span(period)})"
    if before:
        text += f", compared with {before.compared_name}" + (f" ({span(before)})" if before.grain != "Daily" else "")
    return text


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


def points(shown: summaries.Shown) -> list[str]:
    """What exactly people complained about, biggest first, as nested bullets."""
    if not (shown.points or shown.rest):
        return []

    def share(rate: metrics.Rate, with_change: bool = True) -> str:
        change = summaries.moved(rate) if with_change else ""
        return f"{rate.now:.2f}%" + (f", {change}" if change else "")

    lines = [f"- **{summaries.QUESTIONS[-1]}** Biggest complaint first, as a share of all reviews:"]
    for point in shown.points:
        if point.rate is None:
            lines.append(f"  - **{point.label}:** {markdown_safe(point.text)}")
            continue
        exactly = summaries.exactly(point, share)
        lines.append(f"  - **{point.label}** ({share(point.rate)})" + (f": {exactly}." if exactly else ""))
        if point.quote:
            lines[-1] += f"<br/><em>“{markdown_safe(point.quote)}”</em>"
    if shown.rest:
        rest = [f"{p.label} ({share(p.rate)})" + (f", {e}" if (e := summaries.exactly(p, share, 1)) else "") for p in shown.rest]
        lines.append(f"  - **{'The rest' if shown.points else 'All complaints'}:** {'; '.join(rest)}.")
    return lines


def summary_block(df: pd.DataFrame, done: pd.DataFrame, end: date) -> str:
    """The latest day, week, month, quarter and year, finished or not, as the dashboard opens on them."""
    parts = []
    for grain in GRAINS:
        periods = all_periods(grain, end)
        latest = periods[-1]
        shown = summaries.show(done, df, periods, latest)
        lines = [f"<details{' open' if grain == OPEN else ''}>", f"<summary>{title(latest, compared_with(periods, latest))}</summary>", ""]
        lines += [f"- **{question}** {highlight(markdown_safe(answer))}" for question, answer in shown.answers]
        lines += points(shown)
        if not shown.by_ai:
            lines += ["", BY_CODE]
        lines += ["", "</details>"]
        parts.append("\n".join(lines))
    return "\n\n".join(parts + [NOTE])  # a blank line before the note, after the last </details>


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
