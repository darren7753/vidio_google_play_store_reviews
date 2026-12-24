"""Pieces shared by the pages."""

import re
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import streamlit as st

from dashboard import data
from vidio_reviews import summaries

REPO = "https://github.com/darren7753/vidio_google_play_store_reviews"
# Names and roles as given on the model card.
CREDIT = (
    "[Gemma2 9B CPT Sahabat-AI v1 Instruct](https://huggingface.co/GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct), "
    "an open language model for Indonesian, Javanese and Sundanese. Sahabat-AI was started by **GoTo Group** "
    "(PT GoTo Gojek Tokopedia Tbk) and **Indosat Ooredoo Hutchison**, and this model was developed by GoTo and "
    "**AI Singapore**, on top of Google's Gemma 2."
)
# The mark from sahabat-ai.com. Streamlit serves the static folder (see config.toml).
SAHABAT = "![Sahabat-AI](app/static/sahabat-ai.png)"
# Streamlit shrinks images in titles to 12 px, too small to recognize a logo.
SUMMARY_TITLE = """<style>
.st-key-summary summary p { font-size: 1.1rem; }
.st-key-summary summary img { height: 1.4rem; max-height: none; margin-right: 0.4rem; vertical-align: -0.3rem; }
</style>"""
REVIEWS_PAGE = "dashboard/pages/reviews.py"
SENTIMENT_COLORS = {"positive": "green", "neutral": "yellow", "negative": "red"}
SENTIMENT_CHIPS = {"positive": "#0B7A5E", "neutral": "#F2B53A", "negative": "#D93A40"}  # solid, for tables
CHART_HEIGHT = 300


def nice_date(day: date) -> str:
    return f"{day.day} {day:%b %Y}"


def pick_view() -> None:
    """The toolbar: how to split time, and which period to look at."""
    # Streamlit forgets widget values when a button opens another page, while the
    # browser still shows them. So the choices are also kept here and put back.
    kept = st.session_state.setdefault("kept", {})
    end = data.last_full_day(data.data_version())
    with st.container(horizontal=True, vertical_alignment="center"):
        if "grain" not in st.session_state and "grain" in kept:
            st.session_state["grain"] = kept["grain"]
        grain = st.segmented_control(
            "Split time by", list(data.GRAINS), default=None if "grain" in st.session_state else data.DEFAULT_GRAIN,
            required=True, key="grain", bind="query-params", label_visibility="collapsed",
        )  # fmt: skip
        kept["grain"] = grain
        periods = data.all_periods(grain, end)
        starts = [p.start for p in reversed(periods)]
        labels = {p.start: p.label for p in periods}
        key = f"period_{grain}"
        if st.session_state.get(key) not in starts:
            saved = kept.get(key)
            st.session_state[key] = saved if saved in starts else starts[0]
        start = st.selectbox(
            "Period", starts, format_func=labels.get, key=key, label_visibility="collapsed", width=270
        )
        kept[key] = start
    st.session_state["view"] = data.make_view(periods, next(p for p in periods if p.start == start))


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


def change(now: float, before: float | None) -> str | None:
    """A relative change in percent."""
    return f"{(now / before - 1) * 100:+.2f}%" if before else None


def show_reviews(**filters) -> None:
    """Open the Reviews page with filters already set."""
    defaults = {"q": "", "topics": [], "sentiments": [], "stars": [], "release": None, "day": None, "scope": "now"}
    for key, value in (defaults | filters).items():
        st.session_state[f"r_{key}"] = value
    st.switch_page(REVIEWS_PAGE)


def highlight(text: str) -> str:
    """Bold the topics and their numbers, for quick reading."""
    text = text.replace("$", "\\$").replace("_", "\\_")
    text = re.sub(r"\b(\d[\d,]*\.\d+%)", r"**\1**", text)
    for label in data.TOPIC_LABELS.values():
        if label != "Other":
            text = text.replace(label, f"**{label}**", 1)
    return text


VERDICTS = {
    "better": ("Better than {before}", ":green[:material/trending_up:]"),
    "worse": ("Worse than {before}", ":red[:material/trending_down:]"),
    "same": ("No clear change from {before}", ":gray[:material/trending_flat:]"),
    "none": ("The first {grain} with labels", ":gray[:material/flag:]"),
}


def headline(c: data.Comparison) -> str:
    text, icon = VERDICTS[c.verdict]
    grain = {"Daily": "day", "Weekly": "full week", "Monthly": "month", "Quarterly": "quarter", "Yearly": "year"}[c.period.grain]
    text = text.format(before=c.before.compared_name if c.before else "", grain=grain)
    worse = [t for t in c.movers() if t.change > 0]
    better = [t for t in c.movers() if t.change < 0]
    if c.verdict == "worse" and worse:
        text += f", mostly because of {data.TOPIC_LABELS[worse[0].name]}"
    elif c.verdict == "better" and better:
        text += f", mostly because of fewer complaints about {data.TOPIC_LABELS[better[0].name]}"
    elif c.verdict in ("same", "better") and worse:
        text += f", but more complaints about {data.TOPIC_LABELS[worse[0].name]}"
    elif c.verdict in ("same", "worse") and better:
        text += f", {'but' if c.verdict == 'worse' else 'though'} fewer complaints about {data.TOPIC_LABELS[better[0].name]}"
    return f"{icon} {text}"


def said(shown: summaries.Shown) -> str:
    """The last question: what exactly people complained about, biggest first."""
    if not (shown.points or shown.rest):
        return f"- **{summaries.QUESTIONS[-1]}** Nobody complained in this period."
    lines = [f"- **{summaries.QUESTIONS[-1]}** Biggest complaint first, as a share of all reviews:"]
    for point in shown.points:
        if point.rate is None:
            lines.append(f"    - **{point.label}:** {plain(point.text)}")
            continue
        exactly = summaries.exactly(point, _share)
        lines.append(f"    - **{point.label}** {_share(point.rate)}" + (f": {exactly}." if exactly else ""))
        if point.quote:
            lines.append(f"\n        :gray[*“{plain(point.quote)}”*]\n")
    if shown.rest:
        rest = [f"{p.label} {_share(p.rate)}" + (f", {e}" if (e := summaries.exactly(p, _share, 1)) else "") for p in shown.rest]
        lines.append(f"    - **{'The rest' if shown.points else 'All complaints'}:** {'; '.join(rest)}.")
    return "\n".join(lines)


def _share(rate: data.Rate, with_change: bool = True) -> str:
    change = summaries.moved(rate) if with_change else ""
    color = "red" if change.startswith("up") else "green" if change.startswith("down") else "gray"
    return f"{rate.now:.2f}%" + (f" :{color}[{change}]" if change else "")


def plain(text: str) -> str:
    """Reviews can hold characters that Markdown would read as formatting."""
    return re.sub(r"([\\`*_$<>\[\]:~#|])", r"\\\1", text)


def summary_card(reviews: pd.DataFrame, view: data.View, c: data.Comparison) -> None:
    """The written summary, folded because it's long. Its title already gives the short answer."""
    shown = data.summary_of(reviews, view, data.data_version())
    name = f"{SAHABAT} **Sahabat-AI summary**" if shown.by_ai else "**Summary**"
    st.html(SUMMARY_TITLE)
    # The key keeps it open when another period is picked.
    with st.expander(f"{name}   {headline(c)}", key="summary"):
        st.markdown("\n".join(f"- **{question}** {highlight(answer)}" for question, answer in shown.answers) + "\n" + said(shown))
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            if shown.by_ai:
                st.caption(
                    "Written by Sahabat-AI, so it can make mistakes. Its numbers are checked "
                    "against the data, and the quotes are real reviews. The rest is what reviewers said, not proven facts."
                )
            if shown.words and st.button(
                f"Read reviews about {shown.words[0][0]}", icon=":material/arrow_forward:", type="tertiary"
            ):
                show_reviews(q=shown.words[0][0])
            for day in c.unusual.sort_values("negative", ascending=False)["day"].head(3):
                if st.button(f"Read {day.day} {day:%b}", icon=":material/arrow_forward:", type="tertiary", key=f"day_{day:%Y%m%d}"):
                    show_reviews(day=day.date(), sentiments=["negative"])


def delta(change: float, clear: bool, unit: str, color: str = "normal") -> dict:
    """Arguments for st.metric: the change with its unit and color, and whether it could be chance."""
    said = "a clear change" if clear else "could be chance"
    return {"delta": f"{change:+.2f}{unit}", "delta_color": color, "delta_description": said}


def rate_delta(rate: data.Rate) -> dict:
    return {} if rate.change is None else delta(rate.change, rate.clear, " pp", "inverse")


def topic_rows(c: data.Comparison) -> pd.DataFrame:
    return pd.DataFrame(
        [(data.TOPIC_LABELS[t.name], t.now, t.before, t.change, t.clear) for t in c.topics],
        columns=["topic", "now", "before", "change", "clear"],
    ).astype({"before": float, "change": float})


def quotes(found: pd.DataFrame) -> None:
    for review in found.itertuples():
        with st.container(border=True, gap="small"):
            st.text(review.content)
            helpful = f" · found helpful by {review.thumbs_up:,}" if review.thumbs_up else ""
            st.caption(f"{review.score} of 5 stars · {nice_date(review.day)}{helpful}")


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
            if (exact := data.DETAIL_LABELS.get((review["topic"], review["detail"]))) and review["sentiment"] == "negative":
                st.badge(exact, color="gray")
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
            "The Google Play Store shows a new review about 24 hours after it's written. So the latest *full* day is "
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
            "Written reviews of the Vidio app on the Google Play Store in Indonesia. People who only leave stars aren't "
            "included, which is why the average here is much lower than the store rating.\n\n"
            "**Who labels the reviews**\n\n"
            f"{CREDIT} For every review since 2023, it picks the sentiment, one main topic, up to two others and, if it's negative, what exactly is wrong. "
            "It makes mistakes, so read the totals as a guide and check the reviews themselves.\n\n"
            "**Reading the changes**\n\n"
            "**pp** means percentage points: from 10% to 12% is +2 pp. Green is good and red is bad. Numbers always "
            "move a little, and with few reviews they move a lot, so a change is only called *clear* when it's "
            "bigger than chance alone would produce about 19 times out of 20.\n\n"
            "**Periods**\n\n"
            "Weeks are ISO weeks, Monday to Sunday. A period marked *so far* isn't finished, so it's compared with "
            "the same number of days of the one before.\n\n"
            "**Privacy**\n\n"
            "Reviewer names and photos are never stored.\n\n"
            f"An independent project, not affiliated with Vidio or Sahabat-AI. [Source code]({REPO})"
        )
