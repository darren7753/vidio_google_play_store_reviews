from datetime import date

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data


@pytest.mark.parametrize("period", list(data.PERIODS))
@pytest.mark.parametrize("page", ["overview", "topics", "releases", "reviews"])
def test_every_page_runs_for_every_period(page, period):
    app = AppTest.from_file("../streamlit_app.py", default_timeout=60)
    app.session_state["period"] = period
    app.switch_page(f"dashboard/pages/{page}.py").run()
    assert not app.exception, app.exception


def test_windows_hold_whole_steps_and_end_on_the_last_full_day():
    end = date(2026, 12, 19)
    for period in data.PERIODS:
        window = data.make_window(period, end)
        assert window.end == end
        assert window.days % window.step == 0
        assert window.previous.days == window.days
        assert (window.start - window.previous.end).days == 1


def test_a_review_counts_once_per_topic_it_mentions():
    df = pd.DataFrame({"review_id": ["a", "b"], "topic": ["ads", "crash"], "topic2": ["crash", None], "topic3": [None, None]})
    assert data.topic_counts(df, every_mention=False)[["ads", "crash"]].tolist() == [1, 1]
    assert data.topic_counts(df, every_mention=True)[["ads", "crash"]].tolist() == [1, 2]
    assert data.mentioned_with(df, "crash").to_dict() == {"ads": 1}
