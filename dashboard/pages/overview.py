"""How people feel about the app, and when something went wrong."""

import streamlit as st

from dashboard import charts, data, summary, ui

reviews, view = ui.current()
now = data.within(reviews, view.now)
before = data.within(reviews, view.before) if view.before else None
trend = data.within_trend(reviews, view)
version = data.data_version()
store = data.app_stats(version)

box, _ = ui.card(f"Summary of {view.now.title}", "Calculated from the reviews")
with box:
    st.markdown(" ".join(summary.sentences(reviews, view)))

if now.empty:
    st.stop()


def past(measure):
    return measure(before) if before is not None and len(before) else None


def hours(df) -> float:
    return df["reply_hours"].median()


rating_before, hours_before = past(lambda d: d["score"].mean()), past(hours)
sentiment = data.sentiment_over_time(trend, view)
share = data.negative_share(now)

tiles = st.columns(4)
tiles[0].metric(
    "Average rating", f"{now['score'].mean():.2f}",
    None if rating_before is None else f"{now['score'].mean() - rating_before:+.2f}", delta_description=view.versus,
    chart_data=data.mean_over_time(trend, view, "score").dropna().round(2), icon=":material/star:", border=True,
    height="stretch",
    help="Average stars of written reviews. The store rating is higher because it also counts people "
    "who leave stars without writing anything.",
)  # fmt: skip
tiles[1].metric(
    "Written reviews", f"{len(now):,}", ui.change(len(now), past(len)), delta_color="off",
    delta_description=view.versus, chart_data=data.count_over_time(trend, view), chart_type="bar",
    icon=":material/chat:", border=True, height="stretch",
)  # fmt: skip
tiles[2].metric(
    "Negative reviews", f"{share:.2f}%", ui.change(share, past(data.negative_share), points=True),
    delta_color="inverse", delta_description=view.versus,
    chart_data=(sentiment["negative"] / sentiment.sum(axis=1).replace(0, 1) * 100).round(2),
    icon=":material/sentiment_dissatisfied:", border=True, height="stretch",
    help="Of the reviews labeled so far, the share that Sahabat-AI reads as negative.",
)  # fmt: skip
reply = hours(now)
tiles[3].metric(
    "Typical reply time", f"{reply:.2f} h", None if hours_before is None else f"{reply - hours_before:+.2f} h",
    delta_color="inverse", delta_description=view.versus,
    chart_data=data.median_over_time(trend, view, "reply_hours").round(2).dropna(),
    icon=":material/reply:", border=True, height="stretch",
    help=f"Half of Vidio's replies come faster than this. Vidio replied to {now['replied'].mean():.2%} "
    "of the reviews in this period.",
)  # fmt: skip

st.caption(
    f"On Google Play: **{store['rating']:.2f}** store rating from {store['ratings']:,} ratings · "
    f"**{store['installs'] / 1e6:.2f}M** installs · latest version {store['version'].split('-')[0]}"
)

left, right = st.columns([3, 2])
with left:
    box, controls = ui.card("How people feel", f"Reviews by sentiment, {view.trend_name}")
    split = controls.segmented_control(
        "Show", ["Reviews", "Share"], default="Reviews", required=True, key="sentiment_view", label_visibility="collapsed"
    )
    with box:
        ui.chart(
            charts.sentiment(sentiment, view.ticks, data.SENTIMENTS, share=split == "Share"),
            f"Reviews over time by sentiment. {share:.2f}% are negative in {view.now.name}.",
        )
with right:
    box, _ = ui.card("What they complain about", f"Main topic, as a share of negative reviews in {view.now.name}")
    with box:
        bad = data.negative(now)
        if bad.empty:
            st.info("No negative reviews in this period.", icon=":material/check_circle:")
        else:
            top = data.topic_counts(bad, every_mention=False).sort_values(ascending=False)
            top = (top / len(bad) * 100).rename(data.TOPIC_LABELS)
            ui.chart(
                charts.bars(top, "Share", number="%.2f%%"),
                f"Topics of negative reviews. The biggest is {top.index[0]} at {top.iloc[0]:.2f}%.",
            )

left, right = st.columns(2)
with left:
    box, _ = ui.card(
        "Unusual days",
        f"Far more negative reviews than normal, {view.trend_name}",
        help="A day counts as unusual when it has at least twice the usual number of negative reviews, and is "
        "well outside the normal range of the eight weeks before it.",
    )
    with box:
        unusual = data.unusual_days(reviews, view.trend[0].start, view.trend[-1].end)
        if unusual.empty:
            st.info("No unusual days in this time.", icon=":material/check_circle:")
        else:
            table = unusual.assign(
                open=":material/arrow_forward: Read",
                topic=[f"{data.TOPIC_LABELS[r.topic]} ({r.topic_share:.2%})" for r in unusual.itertuples()],
            )[["open", "day", "negative", "usual", "topic"]]
            st.dataframe(
                table,
                hide_index=True,
                height="content" if len(table) <= 8 else ui.CHART_HEIGHT,
                column_config={
                    "open": st.column_config.ButtonColumn("", type="tertiary", key="open_day", help="Read these reviews"),
                    "day": st.column_config.DateColumn("Day", format="D MMM YYYY"),
                    "negative": st.column_config.NumberColumn("Negative"),
                    "usual": st.column_config.NumberColumn("Usual", format="%.2f", help="Middle value of the 8 weeks before"),
                    "topic": st.column_config.TextColumn("Biggest complaint", help="Leaves out \"Other\", which has no clear topic"),
                },
            )
            if click := st.session_state.get("open_day"):
                ui.show_reviews(day=unusual.loc[click.row, "day"].date(), sentiments=["negative"])
with right:
    box, _ = ui.card("Average rating since 2015", "Every full month, whatever period is picked above")
    with box:
        history = data.rating_history(version, data.last_full_day(version))
        ui.chart(
            charts.line(
                history["rating"], [f"{m:%b %Y}" for m in history["month"]], "Average rating",
                number="%.2f", y_min=1, y_max=5,
            ),  # fmt: skip
            f"Monthly average rating since 2015, most recently {history['rating'].iloc[-1]:.2f} out of 5.",
        )
