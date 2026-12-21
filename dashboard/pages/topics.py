"""What people complain about, what is changing, and what comes together."""

import pandas as pd
import streamlit as st

from dashboard import charts, data, ui

reviews, view = ui.current()
bad = data.negative(data.within(reviews, view.now))
earlier = data.negative(data.within(reviews, view.before)) if view.before else None

if bad.empty:
    st.info("No negative reviews in this period.")
    st.stop()

count_by = st.segmented_control(
    "Count",
    ["Main topic", "Every mention"],
    default="Main topic",
    required=True,
    key="count_by",
    bind="query-params",
    label_visibility="collapsed",
    help="Main topic: each review counts once, so the shares add up to 100%. "
    "Every mention: a review counts for each topic it mentions, so they add up to more.",
)
every = count_by == "Every mention"
st.caption(
    f"Based on {len(bad):,} negative reviews in {view.now.title}. "
    + ("With this few, shares jump around a lot. " if len(bad) < 50 else "")
    + ("A review can count for up to three topics, so the shares add up to more than 100%." if every
       else "Each review counts once, under its main topic.")
)  # fmt: skip

source = data.mentions(bad) if every else bad
end = data.last_full_day(data.data_version())
monthly = data.topic_share_by_month(data.negative(reviews), end, every)
counts = data.topic_counts(bad, every)
share = counts / len(bad) * 100
table = pd.DataFrame({"topic": data.TOPIC_LABELS, "reviews": counts, "share": share})
if earlier is not None and len(earlier):
    table["before"] = data.topic_counts(earlier, every) / len(earlier) * 100
    table["change"] = (share - table["before"]).round(2) + 0.0  # no "-0.00"
table["trend"] = [monthly[t].round(2).tolist() for t in table.index]
table = table.sort_values("reviews", ascending=False)

box, _ = ui.card("All topics", "Pick a row to look closer")
with box:
    picked = st.dataframe(
        table,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row-required",
        selection_default={"selection": {"rows": [0]}},
        key="topic_table",
        column_config={
            "topic": st.column_config.TextColumn("Topic", width="medium"),
            "reviews": st.column_config.NumberColumn("Negative reviews", format="localized"),
            "share": st.column_config.ProgressColumn(
                "Share", format="%.2f%%", min_value=0, max_value=float(share.max()), color="blue"
            ),
            "before": st.column_config.NumberColumn("Before", format="%.2f%%", help=f"Share {view.versus}"),
            "change": st.column_config.NumberColumn(
                "Change", format="%+.2f pts", help=f"Change in share {view.versus}"
            ),
            "trend": st.column_config.LineChartColumn("Every month since 2023", y_min=0, color="blue", width="medium"),
        },
    )
topic = table.index[picked.selection.rows[0] if picked.selection.rows else 0]
name = data.TOPIC_LABELS[topic]

st.subheader(name, anchor=False)
left, right = st.columns([3, 2])
with left:
    box, _ = ui.card("Main trend", "Share of negative reviews, every full month since 2023")
    with box:
        ui.chart(
            charts.line(monthly[topic], [f"{m:%b %y}" for m in monthly.index], name, number="%.2f%%", axis="{value}%"),
            f"{name} as a share of negative reviews over time, most recently {monthly[topic].iloc[-1]:.2f}%.",
        )
with right:
    box, _ = ui.card("What else comes up", f"Other topics in negative reviews that mention {name}, {view.now.title}")
    with box:
        others = data.mentioned_with(bad, topic)
        if others.empty:
            st.info("These reviews don't mention any other topic.")
        else:
            others = others.rename(data.TOPIC_LABELS)
            ui.chart(charts.bars(others, "Reviews", number="%,d"), f"{others.index[0]} comes up most with {name}.")

about = source[source["topic"] == topic]
box, controls = ui.card("What people say", f"The most helpful negative reviews on this topic in {view.now.title}, as voted on Google Play")
if controls.button("See all", icon=":material/arrow_forward:", type="tertiary"):
    ui.show_reviews(topics=[topic], sentiments=["negative"])
with box:
    if about.empty:
        st.info("No negative reviews on this topic in this period.")
    for review in about.nlargest(3, ["thumbs_up", "topic_conf"]).itertuples():
        with st.container(border=True, gap="small"):
            st.text(review.content)
            st.caption(
                f"{review.score} of 5 stars · {ui.nice_date(review.day)} · found helpful by {review.thumbs_up:,}"
            )
