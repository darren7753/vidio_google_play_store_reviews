"""Is it better or worse, is it a trend, what is behind it, and what do people say?"""

import pandas as pd
import streamlit as st

from dashboard import charts, data, ui

reviews, view = ui.current()
version = data.data_version()
c = data.compare(reviews, view.now, view.before)
if c is None:
    st.info("Nobody wrote a review in this period.")
    st.stop()
now = data.within(reviews, view.now)
bad = data.negative(now)

ui.verdict_card(reviews, view, c)

against = view.versus if c.before else None
tiles = st.columns(4)
tiles[0].metric(
    "Negative reviews", f"{c.negative.now:.2f}%", **ui.rate_delta(c.negative), delta_description=against,
    border=True, height="stretch", help="The share of all written reviews that Sahabat-AI reads as negative.",
)  # fmt: skip
stars = {}
if c.stars_before is not None:
    note = "" if c.stars_clear else ", not a clear change"
    stars = {"delta": f"{c.stars - c.stars_before:+.2f}{note}", "delta_color": "normal" if c.stars_clear else "off"}
tiles[1].metric(
    "Average rating", f"{c.stars:.2f}", **stars, delta_description=against, border=True, height="stretch",
    help="Of written reviews. The store rating is higher because it also counts people who leave stars without "
    "writing anything.",
)  # fmt: skip
tiles[2].metric(
    "Reviews", f"{c.reviews:,}", ui.change(c.reviews, c.reviews_before or None), delta_color="off",
    delta_description=against, border=True, height="stretch",
)  # fmt: skip
hours = now["reply_hours"].median()
hours_before = data.within(reviews, view.before)["reply_hours"].median() if c.before else float("nan")
tiles[3].metric(
    "Vidio's typical reply time", "–" if pd.isna(hours) else f"{hours:.2f} h",
    None if pd.isna(hours - hours_before) else f"{hours - hours_before:+.2f} h", delta_color="off",
    delta_description=against, border=True, height="stretch",
    help=f"Half of the replies come faster than this. Vidio replied to {now['replied'].mean():.2%} of these reviews.",
)  # fmt: skip

METRICS = {
    "Negative reviews": ("negative", {"number": "%.2f%%", "axis": "{value}%", "y_max": 100}),
    "Rating": ("rating", {"number": "%.2f", "y_min": 1, "y_max": 5}),
    "Reviews": ("reviews", {"number": "%.0f", "kind": "bar"}),
}
left, right = st.columns([11, 9])
with left:
    box, controls = ui.card("Is it a trend?", view.trend_name)
    metric = controls.segmented_control(
        "Metric", list(METRICS), default="Negative reviews", required=True, key="metric", label_visibility="collapsed"
    )
    with box:
        column, options = METRICS[metric]
        values = data.trend(reviews, view)[column]
        ui.chart(
            charts.trend(values, view.ticks, metric, view.trend.index(view.now), **options),
            f"{metric} over time, {view.trend_name.lower()}.",
            height=340,
        )
with right:
    marks = f"The gray mark is {c.before.compared_name}. Colored changes are clear ones." if c.before else ""
    box, _ = ui.card(
        "What is behind it?",
        f"Share of all reviews that complain about it. {marks}",
        help="These add up to the share of negative reviews, so their changes explain its change exactly.",
    )
    with box:
        ui.chart(
            charts.topics(ui.topic_rows(c), c.before.compared_name if c.before else None),
            f"The most common complaint is {data.TOPIC_LABELS[c.topics[0].name]}, in {c.topics[0].now:.2f}% of reviews.",
            height=340,
        )

# Complaints that clearly grew come first, then the biggest ones.
grew = [t for t in c.movers() if t.change > 0]
picked = [*grew, *(t for t in c.topics if t.name != "other" and t.count and t not in grew)][:2]
if picked:
    st.subheader("What are people saying?", anchor=False)
    for column, topic in zip(st.columns(2), picked):
        with column:
            name = data.TOPIC_LABELS[topic.name]
            why = "Clearly growing" if topic in grew else "One of the biggest complaints"
            box, controls = ui.card(name, f"{why}, in {topic.now:.2f}% of reviews")
            if controls.button(f"Read all {topic.count:,}", key=f"read_{topic.name}", icon=":material/arrow_forward:", type="tertiary"):
                ui.show_reviews(topics=[topic.name], sentiments=["negative"])
            with box:
                ui.quotes(data.most_helpful(bad, topic.name, 2))

store = data.app_stats(version)
st.caption(
    f"On Google Play: {store['rating']:.2f} store rating from {store['ratings']:,} ratings · "
    f"{store['installs'] / 1e6:.2f}M installs · latest version {store['version'].split('-')[0]}"
)
