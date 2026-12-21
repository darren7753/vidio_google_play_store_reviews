"""How each app release was received."""

import pandas as pd
import streamlit as st

from dashboard import charts, data, ui

MIN_REVIEWS = 30
version = data.data_version()
end = data.last_full_day(version)
reviews = data.load_reviews(version, end)
now = reviews[reviews["day"] > pd.Timestamp(end) - pd.Timedelta(days=data.RELEASE_DAYS)]
table = data.releases(now, MIN_REVIEWS)

known = now["release"].notna().mean() if len(now) else 0
st.caption(
    f"Always covers the last 12 months, and only releases with at least {MIN_REVIEWS} reviews in that time. Google Play reports the app version for "
    f"{known:.2%} of these reviews; the rest are left out."
)
if table.empty:
    st.info("No release has enough reviews.")
    st.stop()

box, _ = ui.card("Average rating by release", "Oldest to newest, by when people were using them")
with box:
    ui.chart(
        charts.line(table["rating"], list(table.index), "Average rating", number="%.2f", y_min=1, y_max=5),
        f"Average rating of {len(table)} releases; the newest, {table.index[-1]}, has {table['rating'].iloc[-1]:.2f}.",
    )

newest_first = list(table.index[::-1])
if st.session_state.get("release_pick") not in newest_first:
    st.session_state["release_pick"] = newest_first[0]
release = st.selectbox("Release", newest_first, key="release_pick", width=220)
position = newest_first.index(release)
previous = newest_first[position + 1] if position + 1 < len(newest_first) else None
row = table.loc[release]
old = table.loc[previous] if previous else None
versus = f"vs. {previous}" if previous else None

tiles = st.columns(4)
tiles[0].metric(
    "Average rating", f"{row.rating:.2f}", None if old is None else f"{row.rating - old.rating:+.2f}",
    delta_description=versus, border=True, height="stretch",
)  # fmt: skip
tiles[1].metric(
    "Negative reviews", f"{row.negative:.2%}",
    None if old is None else ui.change(row.negative * 100, old.negative * 100, points=True),
    delta_color="inverse", delta_description=versus, border=True, height="stretch",
)  # fmt: skip
tiles[2].metric("Reviews", f"{row.reviews:,.0f}", border=True, height="stretch")
tiles[3].metric(
    "First seen", ui.nice_date(row.first_day), border=True, height="stretch",
    help="The first review from this release in the last 12 months, which can be a few days after it came out.",
)  # fmt: skip


def mix(name: str) -> pd.Series:
    bad = data.negative(now[now["release"] == name])
    return data.topic_counts(bad, every_mention=False) / max(len(bad), 1) * 100


left, right = st.columns([3, 2])
with left:
    box, controls = ui.card(
        "What people complained about", "Main topic, as a share of negative reviews",
        help="Small releases swing a lot, so look for big differences only.",
    )  # fmt: skip
    if controls.button("Read reviews", icon=":material/arrow_forward:", type="tertiary"):
        ui.show_reviews(release=release, scope="all")
    with box:
        shares = pd.DataFrame({release: mix(release)})
        if previous:
            shares[previous] = mix(previous)
        shares = shares.sort_values(release, ascending=False).rename(index=data.TOPIC_LABELS)
        spec = charts.compare(shares, number="%.2f%%") if previous else charts.bars(shares[release], release, number="%.2f%%")
        ui.chart(spec, f"Complaints about {release}, led by {shares.index[0]}.", height=360)
with right:
    box, _ = ui.card("All releases", "In the last 12 months")
    with box:
        st.dataframe(
            table.iloc[::-1].reset_index().assign(negative=lambda d: d["negative"] * 100),
            hide_index=True,
            height=360,
            column_config={
                "release": st.column_config.TextColumn("Release"),
                "reviews": st.column_config.NumberColumn("Reviews"),
                "rating": st.column_config.NumberColumn("Rating", format="%.2f"),
                "first_day": st.column_config.DateColumn("First seen", format="D MMM YYYY"),
                "negative": st.column_config.NumberColumn("Negative", format="%.2f%%"),
            },
        )
