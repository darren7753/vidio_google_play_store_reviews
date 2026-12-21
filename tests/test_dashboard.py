from datetime import date

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data
from vidio_reviews import metrics


END = date(2026, 12, 19)  # a Saturday


@pytest.mark.parametrize("grain", list(data.GRAINS))
@pytest.mark.parametrize("page", ["overview", "topics", "reviews"])
def test_every_page_runs_for_every_grain(page, grain):
    app = AppTest.from_file("../streamlit_app.py", default_timeout=60)
    app.session_state["grain"] = grain
    app.switch_page(f"dashboard/pages/{page}.py").run()
    assert not app.exception, app.exception
    oldest = data.all_periods(grain, app.session_state["view"].now.end)[0]
    app.selectbox(key=f"period_{grain}").set_value(oldest.start).run()  # it has nothing before it
    assert not app.exception, app.exception
    assert app.session_state["view"].before is None


def test_every_grain_opens_on_the_latest_period():
    app = AppTest.from_file("../streamlit_app.py", default_timeout=60)
    for grain in data.GRAINS:
        app.session_state["grain"] = grain
        app.run()
        assert app.session_state["view"].now.end == data.last_full_day(data.data_version())


def test_iso_week_year_differs_from_the_calendar_year():
    week = next(p for p in data.all_periods("Weekly", END) if p.start == date(2024, 12, 30))
    assert week.label.startswith("2025-W01")


def test_unfinished_periods_compare_the_same_number_of_days():
    periods = data.all_periods("Yearly", END)
    view = data.make_view(periods, periods[-1])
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
    found = metrics.unusual_days(df, date(2026, 3, 1), date(2026, 3, 3))
    assert found[["day", "negative", "topic"]].values.tolist() == [[bad_day, 40, "content"]]


def test_a_button_keeps_the_picked_period_on_the_next_page():
    app = AppTest.from_file("../streamlit_app.py", default_timeout=60).switch_page("dashboard/pages/topics.py").run()
    app.selectbox(key="period_Weekly").set_value(date(2026, 1, 19)).run()
    next(b for b in app.button if b.label.startswith("Read all")).click().run()
    assert not app.exception, app.exception
    assert app.session_state["view"].now.start == date(2026, 1, 19)
    assert len(app.dataframe[0].value) > 0
    assert app.dataframe[0].value["written_at"].between("2026-01-19", "2026-01-26").all()


def test_releases_ignores_the_picked_period():
    app = AppTest.from_file("../streamlit_app.py", default_timeout=60).switch_page("dashboard/pages/releases.py").run()
    assert not app.exception, app.exception
    assert not [s for s in app.selectbox if s.key.startswith("period_")]


@pytest.mark.parametrize("grain", list(data.GRAINS))
def test_trend_follows_the_picked_grain_and_includes_the_picked_period(grain):
    periods = data.all_periods(grain, END)
    for picked in (periods[0], periods[len(periods) // 2], periods[-1]):
        view = data.make_view(periods, picked)
        assert picked in view.trend
        assert {p.grain for p in view.trend} == {grain}
        assert len(view.trend) == min(data.GRAINS[grain], len(periods))


def test_months_sit_between_weeks_and_quarters():
    assert list(data.GRAINS) == ["Daily", "Weekly", "Monthly", "Quarterly", "Yearly"]
    periods = data.all_periods("Monthly", END)
    view = data.make_view(periods, periods[-1])
    assert (periods[0].label, view.now.label, view.versus) == ("Jan 2023", "Dec 2026, so far", "vs. the same days of Nov 2026")
    assert (view.before.start, view.before.end) == (date(2026, 11, 1), date(2026, 11, 19))
