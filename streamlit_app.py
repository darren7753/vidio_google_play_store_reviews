"""Vidio reviews dashboard: `uv run streamlit run streamlit_app.py`"""

from pathlib import Path

import streamlit as st

from dashboard import data, ui

STATIC = Path(__file__).parent / "static"

st.set_page_config(page_title="Vidio Reviews", page_icon=str(STATIC / "icon.png"), layout="wide")
st.logo(STATIC / "logo.png", size="large")

page = st.navigation(
    [
        st.Page("dashboard/pages/overview.py", title="Overview", icon=":material/insights:", default=True),
        st.Page("dashboard/pages/topics.py", title="Topics", icon=":material/topic:"),
        st.Page("dashboard/pages/releases.py", title="Releases", icon=":material/rocket_launch:"),
        st.Page("dashboard/pages/reviews.py", title="Reviews", icon=":material/reviews:"),
    ],
    position="top",
)

with st.container(horizontal=True, vertical_alignment="center"):
    st.title(page.title, anchor=False)
    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", width="content"):
        ui.freshness(data.last_full_day(data.data_version()))
        ui.about()

st.segmented_control(
    "Period",
    list(data.PERIODS),
    default=data.DEFAULT_PERIOD,
    required=True,
    key="period",
    bind="query-params",
    label_visibility="collapsed",
)

page.run()
