from datetime import date

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data


END = date(2026, 12, 19)  # a Saturday


@pytest.mark.parametrize("grain", list(data.GRAINS))
@pytest.mark.parametrize("page", ["overview", "topics", "releases", "reviews"])
def test_every_page_runs_for_every_grain(page, grain):
    app = AppTest.from_file("../streamlit_app.py", default_timeout=60)
    app.session_state["grain"] = grain
    app.switch_page(f"dashboard/pages/{page}.py").run()
    assert not app.exception, app.exception
    picker = next(s for s in app.selectbox if s.key.startswith("period_"))
    picker.select_index(len(picker.options) - 1).run()  # the oldest period, which has nothing before it
    assert not app.exception, app.exception


def test_weekly_opens_on_the_latest_full_iso_week():
    now = data.default_period(data.all_periods("Weekly", END))
    assert (now.start, now.end, now.label) == (date(2026, 12, 7), date(2026, 12, 13), "2026-W50 (7 Dec – 13 Dec)")


def test_iso_week_year_differs_from_the_calendar_year():
    week = next(p for p in data.all_periods("Weekly", END) if p.start == date(2024, 12, 30))
    assert week.label.startswith("2025-W01")


def test_unfinished_periods_compare_the_same_number_of_days():
    periods = data.all_periods("Yearly", END)
    view = data.make_view(periods, data.default_period(periods))
    assert view.now.so_far and view.now.label == "2026, so far"
    assert (view.before.start, view.before.end) == (date(2025, 1, 1), date(2025, 12, 19))
    assert view.versus == "vs. the same days of 2025"


@pytest.mark.parametrize("grain", list(data.GRAINS))
def test_periods_cover_every_day_once(grain):
    periods = data.all_periods(grain, END)
    assert periods[-1].end == END
    assert all((b.start - a.full_end).days == 1 for a, b in zip(periods, periods[1:]))


def test_a_review_counts_once_per_topic_it_mentions():
    df = pd.DataFrame({"review_id": ["a", "b"], "topic": ["ads", "crash"], "topic2": ["crash", None], "topic3": [None, None]})
    assert data.topic_counts(df, every_mention=False)[["ads", "crash"]].tolist() == [1, 1]
    assert data.topic_counts(df, every_mention=True)[["ads", "crash"]].tolist() == [1, 2]
    assert data.mentioned_with(df, "crash").to_dict() == {"ads": 1}


def test_unusual_days_name_a_real_topic():
    calm = [(pd.Timestamp("2026-01-01") + pd.Timedelta(days=d), "ads") for d in range(60) for _ in range(3)]
    bad_day = pd.Timestamp("2026-03-02")
    rows = calm + [(bad_day, "other")] * 30 + [(bad_day, "content")] * 10
    df = pd.DataFrame(rows, columns=["day", "topic"]).assign(sentiment="negative")
    found = data.unusual_days(df, date(2026, 3, 1), date(2026, 3, 3))
    assert found[["day", "negative", "topic"]].values.tolist() == [[bad_day, 40, "content"]]
