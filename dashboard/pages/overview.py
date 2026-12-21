"""How people feel about the app, and when something went wrong."""

import streamlit as st

from dashboard import charts, data, ui

reviews, window = ui.current()
now = data.within(reviews, window)
before = data.within(reviews, window.previous) if window.has_previous else None
versus = f"vs. {st.session_state['period']} before" if window.has_previous else None
version = data.data_version()
store = data.app_stats(version)


def negative_share(df) -> float:
    return (df["sentiment"] == "negative").sum() / max(df["sentiment"].notna().sum(), 1) * 100


def past(measure):
    return measure(before) if before is not None else None


sentiment = data.sentiment_over_time(now, window)
rating = data.mean_over_time(now, window, "score")
rating_change = None if before is None else f"{now['score'].mean() - before['score'].mean():+.2f}"
share = negative_share(now)
hours = now["reply_hours"].median()
hours_before = past(lambda d: d["reply_hours"].median())

tiles = st.columns(4)
tiles[0].metric(
    "Average rating", f"{now['score'].mean():.2f}", rating_change, delta_description=versus,
    chart_data=rating.dropna().round(2), icon=":material/star:", border=True, height="stretch",
    help="Average stars of written reviews. The store rating is higher because it also counts people "
    "who leave stars without writing anything.",
)  # fmt: skip
tiles[1].metric(
    "Written reviews", f"{len(now):,}", ui.change(len(now), past(len)), delta_color="off",
    delta_description=versus, chart_data=data.count_over_time(now, window), chart_type="bar",
    icon=":material/chat:", border=True, height="stretch",
)  # fmt: skip
tiles[2].metric(
    "Negative reviews", f"{share:.2f}%", ui.change(share, past(negative_share), points=True),
    delta_color="inverse", delta_description=versus,
    chart_data=(sentiment["negative"] / sentiment.sum(axis=1).replace(0, 1) * 100).round(2),
    icon=":material/sentiment_dissatisfied:", border=True, height="stretch",
    help="Share of labeled reviews (3 words or more) that Sahabat-AI reads as negative.",
)  # fmt: skip
tiles[3].metric(
    "Typical reply time", f"{hours:.2f} h", None if hours_before is None else f"{hours - hours_before:+.2f} h",
    delta_color="inverse", delta_description=versus,
    chart_data=now.groupby(data.point_of(now, window))["reply_hours"].median().round(2).dropna(),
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
    box, controls = ui.card("How people feel", f"Reviews by sentiment. {ui.step_note(window)}.")
    view = controls.segmented_control(
        "View", ["Reviews", "Share"], default="Reviews", required=True, key="sentiment_view", label_visibility="collapsed"
    )
    with box:
        ui.chart(
            charts.sentiment(sentiment, data.SENTIMENTS, share=view == "Share"),
            f"Reviews over time by sentiment. {share:.2f}% are negative.",
        )
with right:
    box, _ = ui.card("What they complain about", "Main topic, as a share of negative reviews")
    with box:
        bad = data.negative(now)
        top = data.topic_counts(bad, every_mention=False).sort_values(ascending=False)
        top = (top / max(len(bad), 1) * 100).rename(data.TOPIC_LABELS)
        ui.chart(
            charts.bars(top, "Share", number="%.2f%%"),
            f"Topics of negative reviews. The biggest is {top.index[0]} at {top.iloc[0]:.2f}%.",
        )

left, right = st.columns(2)
with left:
    box, _ = ui.card(
        "Unusual days",
        "Far more negative reviews than normal",
        help="A day counts as unusual when it has at least twice the usual number of negative reviews, and is "
        "well outside the normal range of the eight weeks before it.",
    )
    with box:
        unusual = data.unusual_days(reviews, window)
        if unusual.empty:
            st.info("No unusual days in this period.", icon=":material/check_circle:")
        else:
            table = unusual.assign(
                open=":material/arrow_forward: Read",
                topic=[f"{data.TOPIC_LABELS[r.topic]} ({r.topic_share:.2%})" for r in unusual.itertuples()],
            )[["open", "day", "negative", "usual", "topic"]]
            st.dataframe(
                table,
                hide_index=True,
                height=ui.CHART_HEIGHT,
                column_config={
                    "open": st.column_config.ButtonColumn("", type="tertiary", key="open_day", help="Read these reviews"),
                    "day": st.column_config.DateColumn("Day", format="D MMM YYYY"),
                    "negative": st.column_config.NumberColumn("Negative"),
                    "usual": st.column_config.NumberColumn("Usual", format="%.2f", help="Middle value of the 8 weeks before"),
                    "topic": st.column_config.TextColumn("Mostly about"),
                },
            )
            if click := st.session_state.get("open_day"):
                ui.show_reviews(day=unusual.loc[click.row, "day"].date(), sentiments=["negative"])
with right:
    box, _ = ui.card("Average rating since 2015", "Every full month, whatever period is picked above")
    with box:
        history = data.rating_history(version, window.end)
        ui.chart(
            charts.line(
                history.set_index("month")["rating"],
                "Average rating",
                number="%.2f",
                y_min=1,
                y_max=5,
                labels=[f"{m:%b %Y}" for m in history["month"]],
            ),
            f"Monthly average rating since 2015, most recently {history['rating'].iloc[-1]:.2f} out of 5.",
        )
