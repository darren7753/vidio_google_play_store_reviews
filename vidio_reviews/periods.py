"""Days, ISO weeks, months, quarters and years, shared by the dashboard and the summaries."""

from dataclasses import dataclass, replace
from datetime import date, timedelta

import pandas as pd

FIRST_LABELED_DAY = date(2023, 1, 1)
# The Google Play Store shows a review about 24 hours after it is written, so a scrape can
# only complete the day before yesterday.
DELAY_DAYS = 2


def last_full_day(scraped_on: str) -> date:
    """The latest complete Jakarta day in a scrape made on this date."""
    return date.fromisoformat(scraped_on) - timedelta(DELAY_DAYS)


FREQ = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}


def _day(day: date) -> str:
    return f"{day.day} {day:%b}"


@dataclass(frozen=True)
class Period:
    """A day, ISO week (Monday to Sunday), month, quarter or year. `end` is the last day with data."""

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
        if self.grain == "Monthly":
            return f"{self.start:%b %Y}"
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
    def heading(self) -> str:
        """Short and capitalized, for chart labels and buttons."""
        name = self.name[0].upper() + self.name[1:]
        return f"{name}, same days" if self.so_far else name

    @property
    def compared_name(self) -> str:
        """For 'vs. ...': a cut period is the same days of the one before an unfinished period."""
        return f"the same days of {self.name}" if self.so_far else self.name

    @property
    def when(self) -> str:
        """'in week 49', 'on 18 Dec 2026' or 'in the same days of Q3 2026'."""
        return f"{'on' if self.grain == 'Daily' else 'in'} {self.compared_name}"

    @property
    def title(self) -> str:
        return f"{self.name}, so far" if self.so_far else self.name


def all_periods(grain: str, end: date) -> list[Period]:
    """Every period since 2023, oldest first. Only the last one can be unfinished."""
    first = FIRST_LABELED_DAY
    if grain == "Weekly":  # start on a Monday
        first += timedelta(-first.weekday() % 7)
    found = []
    for p in pd.period_range(first, end, freq=FREQ[grain]):
        full_end = p.end_time.date()
        found.append(Period(grain, p.start_time.date(), min(full_end, end), full_end))
    return found


def compared_with(periods: list[Period], now: Period) -> Period | None:
    """The period before, cut to the same number of days if `now` isn't finished."""
    at = periods.index(now)
    if not at:
        return None
    before = periods[at - 1]
    if now.so_far:
        before = replace(before, end=min(before.start + (now.end - now.start), before.full_end))
    return before
