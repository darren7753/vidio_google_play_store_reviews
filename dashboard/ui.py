"""Pieces shared by the pages."""

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import streamlit as st

from dashboard import data

REPO = "https://github.com/darren7753/vidio_google_play_store_reviews"
# Names and roles as given on the model card.
CREDIT = (
    "[Gemma2 9B CPT Sahabat-AI v1 Instruct](https://huggingface.co/GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct), "
    "an open language model for Indonesian, Javanese and Sundanese. Sahabat-AI was started by **GoTo Group** "
    "(PT GoTo Gojek Tokopedia Tbk) and **Indosat Ooredoo Hutchison**, and this model was developed by GoTo and "
    "**AI Singapore**, on top of Google's Gemma 2."
)
REVIEWS_PAGE = "dashboard/pages/reviews.py"
SENTIMENT_COLORS = {"positive": "green", "neutral": "yellow", "negative": "red"}
CHART_HEIGHT = 300


def nice_date(day: date) -> str:
    return f"{day.day} {day:%b %Y}"


def pick_view() -> None:
    """The toolbar: how to split time, and which period to look at."""
    end = data.last_full_day(data.data_version())
    with st.container(horizontal=True, vertical_alignment="center"):
        grain = st.segmented_control(
            "Split time by", list(data.GRAINS), default=data.DEFAULT_GRAIN, required=True, key="grain",
            bind="query-params", label_visibility="collapsed",
        )  # fmt: skip
        periods = data.all_periods(grain, end)
        default = data.default_period(periods)
        newest_first = periods[::-1]
        period = st.selectbox(
            "Period", newest_first, index=newest_first.index(default), format_func=lambda p: p.label,
            key=f"period_{grain}_{end}", label_visibility="collapsed", width=250,
        )  # fmt: skip
    st.session_state["view"] = data.make_view(periods, period)


def current() -> tuple[pd.DataFrame, data.View]:
    """All reviews, and the period picked in the toolbar."""
    version = data.data_version()
    return data.load_reviews(version, data.last_full_day(version)), st.session_state["view"]


def card(title: str, caption: str | None = None, help: str | None = None):
    """A bordered card. Returns the card and a slot for controls in its header."""
    box = st.container(border=True, height="stretch")
    with box.container(horizontal=True, vertical_alignment="center", gap="small"):
        with st.container(gap=None):
            st.markdown(f"**{title}**", help=help)
            if caption:
                st.caption(caption)
        controls = st.container(horizontal=True, horizontal_alignment="right", width="content")
    return box, controls


def chart(spec: dict, alt: str, height: int = CHART_HEIGHT, **kwargs):
    return st.echarts_chart(spec, height=height, alt=alt, **kwargs)


def change(now: float, before: float | None, *, points: bool = False, digits: int = 2) -> str | None:
    """A signed difference: in percentage points, or relative in percent."""
    if before is None or pd.isna(before) or pd.isna(now):
        return None
    if points:
        return f"{now - before:+.{digits}f} pts"
    return f"{(now / before - 1) * 100:+.2f}%" if before else None


def show_reviews(**filters) -> None:
    """Open the Reviews page with filters already set."""
    defaults = {"q": "", "topics": [], "sentiments": [], "stars": [], "release": None, "day": None, "scope": "period"}
    for key, value in (defaults | filters).items():
        st.session_state[f"r_{key}"] = value
    st.switch_page(REVIEWS_PAGE)


def topic_list(row) -> list[str]:
    return [data.TOPIC_LABELS[t] for t in (row.topic, row.topic2, row.topic3) if isinstance(t, str)]


@st.dialog("Review", position="right", width=480, icon=":material/reviews:")
def review_drawer(review: dict) -> None:
    st.markdown(f"{':material/star:' * int(review['score'])} **{review['score']} of 5**")
    st.text(review["content"] or "")
    if isinstance(review["sentiment"], str):
        with st.container(horizontal=True, gap="small"):
            st.badge(data.SENTIMENTS[review["sentiment"]], color=SENTIMENT_COLORS[review["sentiment"]])
            st.badge(data.TOPIC_LABELS[review["topic"]], color="gray")
            for key in ("topic2", "topic3"):
                if isinstance(review[key], str):
                    st.badge(f"also {data.TOPIC_LABELS[review[key]]}", color="gray")
        st.caption(
            f"Labeled by Sahabat-AI, which was {review['topic_conf']:.2%} sure of the main topic "
            f"and {review['sentiment_conf']:.2%} sure of the sentiment. It can be wrong."
        )
    else:
        st.caption("Not labeled yet. Sahabat-AI labels new reviews once a day.")
    hours = review["reply_hours"]
    reply = "Yes" if review["replied"] else "No"
    if pd.notna(hours):
        reply = f"Yes, after {hours * 60:.0f} minutes" if hours < 1 else f"Yes, after {hours:,.2f} hours"
    st.table(
        {
            "Written": f"{review['written_at']:%-d %b %Y, %H:%M} (Jakarta)",
            "App version": review["app_version"] if isinstance(review["app_version"], str) else "Not reported",
            "Found helpful by": f"{review['thumbs_up']:,}",
            "Vidio replied": reply,
        }
    )


def freshness(end: date) -> None:
    """Say how fresh the data is, and why yesterday is missing."""
    with st.popover(f"Data up to {nice_date(end)}", icon=":material/schedule:", type="tertiary"):
        st.markdown(
            f"**Why does it stop at {nice_date(end)}?**\n\n"
            "Google Play shows a new review about 24 hours after it's written. So the latest *full* day is "
            "always the day before yesterday, and this dashboard only shows full days. Otherwise the last "
            "day would always look like a sudden drop.\n\n"
            "This delay is Google's, not this project's. It's what we've observed, not something Google documents."
        )
    today = datetime.now(timezone(timedelta(hours=7))).date()
    if (today - end).days > data.DELAY_DAYS + 2:
        st.badge("Update is late", icon=":material/warning:", color="orange", help="The daily job may have failed.")


def about() -> None:
    with st.popover("About", icon=":material/info:", type="tertiary"):
        st.markdown(
            "**What this shows**\n\n"
            "Written reviews of the Vidio app on Google Play in Indonesia. People who only leave stars aren't "
            "included, which is why the average here is much lower than the store rating.\n\n"
            "**Who labels the reviews**\n\n"
            f"{CREDIT} It picks the sentiment, one main topic and up to two others for every review since 2023. "
            "It makes mistakes, so read the totals as a guide and check the reviews themselves.\n\n"
            "**Periods**\n\n"
            "Weeks are ISO weeks, Monday to Sunday. A period marked *so far* isn't finished, so it's compared with "
            "the same number of days of the one before.\n\n"
            "**Privacy**\n\n"
            "Reviewer names and photos are never stored.\n\n"
            f"An independent project, not affiliated with Vidio. [Source code]({REPO})"
        )
