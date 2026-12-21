"""Was a release received better or worse than the one before it?"""

import pandas as pd
import streamlit as st

from dashboard import charts, data, ui
from vidio_reviews.metrics import compare_groups

MIN_REVIEWS = 30
version = data.data_version()
end = data.last_full_day(version)
reviews = data.load_reviews(version, end)
now = reviews[reviews["day"] > pd.Timestamp(end) - pd.Timedelta(days=data.RELEASE_DAYS)]
table = data.releases(now, MIN_REVIEWS)
if table.empty:
    st.info("No release has enough reviews.")
    st.stop()

newest_first = list(table.index[::-1])
if st.session_state.get("release_pick") not in newest_first:
    st.session_state["release_pick"] = newest_first[0]
release = st.selectbox("Release", newest_first, key="release_pick", width=220, label_visibility="collapsed")
position = newest_first.index(release)
previous = newest_first[position + 1] if position + 1 < len(newest_first) else None


def of(name: str | None) -> pd.DataFrame:
    return now[now["release"] == name] if name else now.iloc[:0]


c = compare_groups(of(release), of(previous), None, None, now.iloc[:0])
against = f"vs. {previous}" if previous else None
with st.container(border=True):
    text, icon = ui.VERDICTS[c.verdict]
    text = text.format(before=previous) if previous else "The oldest release here"
    st.subheader(f"{icon} {text}", anchor=False)
    moved = [f"{'more' if t.change > 0 else 'fewer'} complaints about **{data.TOPIC_LABELS[t.name]}** ({t.change:+.2f} points)" for t in c.movers()]
    st.markdown(
        f"Release {release} was first seen on {ui.nice_date(table.loc[release].first_day)}. "
        + (f"Clear changes: {', '.join(moved)}." if moved else "No single complaint clearly grew or shrank." if previous else "")
    )
tiles = st.columns(3)
tiles[0].metric(
    "Negative reviews", f"{c.negative.now:.2f}%", **ui.rate_delta(c.negative), delta_description=against, border=True, height="stretch"
)
stars = {}
if previous:
    note = "" if c.stars_clear else ", not a clear change"
    stars = {"delta": f"{c.stars - c.stars_before:+.2f}{note}", "delta_color": "normal" if c.stars_clear else "off"}
tiles[1].metric("Average rating", f"{c.stars:.2f}", **stars, delta_description=against, border=True, height="stretch")
tiles[2].metric("Reviews", f"{c.reviews:,}", border=True, height="stretch")

left, right = st.columns([11, 9])
with left:
    box, _ = ui.card("Is it a trend?", "Negative reviews by release, in the order people used them")
    with box:
        ui.chart(
            charts.trend(
                table["negative"] * 100, list(table.index), "Negative reviews", list(table.index).index(release),
                number="%.2f%%", axis="{value}%", y_max=100,
            ),  # fmt: skip
            f"Share of negative reviews for {len(table)} releases.",
            height=340,
        )
with right:
    marks = f" The gray mark is {previous}. Colored changes are clear ones." if previous else ""
    box, controls = ui.card("What is behind it?", f"Share of all reviews that complain about it.{marks}")
    if controls.button("Read", icon=":material/arrow_forward:", type="tertiary"):
        ui.show_reviews(release=release, scope="all")
    with box:
        ui.chart(charts.topics(ui.topic_rows(c), previous), f"Complaints about release {release}.", height=340)

known = now["release"].notna().mean()
st.caption(
    f"Covers the last 12 months and releases with at least {MIN_REVIEWS} reviews. Google Play reports the app version for "
    f"{known:.2%} of these reviews; the rest are left out."
)
