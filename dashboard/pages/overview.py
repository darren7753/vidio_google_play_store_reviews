"""One period next to the one before it, then the main trends."""

import pandas as pd
import streamlit as st

from dashboard import charts, data, ui

reviews, view = ui.current()
now = data.within(reviews, view.now)
before = data.within(reviews, view.before) if view.before else reviews.iloc[:0]
version = data.data_version()
end = data.last_full_day(version)
store = data.app_stats(version)
bad, bad_before = data.negative(now), data.negative(before)

ui.summary_card(reviews, view)

if now.empty:
    st.stop()


def difference(measure, unit: str = "") -> str | None:
    """This period minus the one before."""
    if before.empty:
        return None
    change = measure(now) - measure(before)
    return None if pd.isna(change) else f"{change:+.2f}{unit}"


def rating(df) -> float:
    return df["score"].mean()


def hours(df) -> float:
    return df["reply_hours"].median()


tiles = st.columns(4)
tiles[0].metric(
    "Average rating", f"{rating(now):.2f}", difference(rating), delta_description=view.versus,
    icon=":material/star:", border=True, height="stretch",
    help="Average stars of written reviews. The store rating is higher because it also counts people "
    "who leave stars without writing anything.",
)  # fmt: skip
tiles[1].metric(
    "Written reviews", f"{len(now):,}", ui.change(len(now), len(before) or None), delta_color="off",
    delta_description=view.versus, icon=":material/chat:", border=True, height="stretch",
)  # fmt: skip
tiles[2].metric(
    "Negative reviews", f"{data.negative_share(now):.2f}%", difference(data.negative_share, " pts"),
    delta_color="inverse", delta_description=view.versus,
    icon=":material/sentiment_dissatisfied:", border=True, height="stretch",
    help="Of the labeled reviews, the share that Sahabat-AI reads as negative.",
)  # fmt: skip
tiles[3].metric(
    "Typical reply time", "–" if pd.isna(hours(now)) else f"{hours(now):.2f} h", difference(hours, " h"),
    delta_color="inverse", delta_description=view.versus, icon=":material/reply:", border=True, height="stretch",
    help=f"Half of Vidio's replies come faster than this. Vidio replied to {now['replied'].mean():.2%} "
    "of the reviews in this period.",
)  # fmt: skip

names = [view.now.title[0].upper() + view.now.title[1:]] + ([view.before.heading] if len(before) else [])
left, right = st.columns(2)
with left:
    box, _ = ui.card("How people feel", "Share of reviews by sentiment")
    with box:
        shares = pd.DataFrame(
            [df["sentiment"].value_counts(normalize=True).reindex(list(data.SENTIMENTS), fill_value=0) * 100
             for df in (now, before)[: len(names)]],
            index=names,
        )  # fmt: skip
        ui.chart(
            charts.sentiment_split(shares, data.SENTIMENTS),
            f"{shares['negative'].iloc[0]:.2f}% negative and {shares['positive'].iloc[0]:.2f}% positive in {view.now.title}.",
        )
with right:
    box, _ = ui.card("What they complain about", "Main topic, as a share of negative reviews")
    with box:
        if bad.empty:
            st.info("No negative reviews in this period.", icon=":material/check_circle:")
        else:
            table = pd.DataFrame({names[0]: data.topic_counts(bad, False) / len(bad) * 100})
            if len(bad_before):
                table[names[1]] = data.topic_counts(bad_before, False) / len(bad_before) * 100
            table = table.sort_values(names[0], ascending=False).rename(index=data.TOPIC_LABELS)
            spec = (
                charts.compare(table, number="%.2f%%")
                if len(table.columns) > 1
                else charts.bars(table[names[0]], "Share", number="%.2f%%")
            )
            ui.chart(spec, f"The biggest complaint is {table.index[0]}, at {table.iloc[0, 0]:.2f}%.", height=340)

unusual = data.unusual_days(reviews, view.now.start, view.now.end)
if len(unusual):
    box, _ = ui.card(
        "Unusual days" if view.now.grain != "Daily" else "An unusual day",
        f"Far more negative reviews than normal in {view.now.title}",
        help="A day counts as unusual when it has at least twice the usual number of negative reviews, and is "
        "well outside the normal range of the eight weeks before it.",
    )
    with box:
        table = unusual.assign(
            open=":material/arrow_forward: Read",
            topic=[f"{data.TOPIC_LABELS[r.topic]} ({r.topic_share:.2%})" for r in unusual.itertuples()],
        )[["open", "day", "negative", "usual", "topic"]]
        st.dataframe(
            table,
            hide_index=True,
            width="content",
            column_config={
                "open": st.column_config.ButtonColumn("", type="tertiary", key="open_day", help="Read these reviews"),
                "day": st.column_config.DateColumn("Day", format="ddd, D MMM YYYY"),
                "negative": st.column_config.NumberColumn("Negative reviews"),
                "usual": st.column_config.NumberColumn("Usual", format="%.2f", help="Middle value of the 8 weeks before"),
                "topic": st.column_config.TextColumn("Biggest complaint", help='Leaves out "Other", which has no clear topic'),
            },
        )
        if click := st.session_state.get("open_day"):
            ui.show_reviews(day=unusual.loc[click.row, "day"].date(), sentiments=["negative"])

st.caption(
    f"On Google Play today: **{store['rating']:.2f}** store rating from {store['ratings']:,} ratings · "
    f"**{store['installs'] / 1e6:.2f}M** installs · latest version {store['version'].split('-')[0]}"
)

with st.container(gap=None):
    st.subheader("Main trends", anchor=False)
    st.caption("Every full month since 2023. These don't change with the period picked above.")

ticks = [f"{m:%b %y}" for m in data.full_months(end)]
left, right = st.columns([3, 2])
with left:
    box, controls = ui.card("Reviews and sentiment", "Reviews per month")
    split = controls.segmented_control(
        "Show", ["Reviews", "Share"], default="Reviews", required=True, key="sentiment_view", label_visibility="collapsed"
    )
    with box:
        ui.chart(
            charts.sentiment(data.sentiment_by_month(reviews, end), ticks, data.SENTIMENTS, share=split == "Share"),
            "Reviews per month since 2023 by sentiment.",
        )
with right:
    box, _ = ui.card("Average rating", "Stars of written reviews")
    with box:
        monthly = data.rating_by_month(reviews, end)
        ui.chart(
            charts.line(monthly, ticks, "Average rating", number="%.2f", y_min=1, y_max=5),
            f"Average rating per month since 2023, most recently {monthly.iloc[-1]:.2f}.",
        )
box, _ = ui.card("Biggest complaints", "Share of negative reviews, for the four biggest topics since 2023")
with box:
    every_bad = data.negative(reviews)
    biggest = every_bad.loc[every_bad["topic"] != "other", "topic"].value_counts().index[:4]
    shares = data.topic_share_by_month(every_bad, end)[list(biggest)].rename(columns=data.TOPIC_LABELS)
    ui.chart(charts.lines(shares, ticks, number="%.2f%%", axis="{value}%"), f"Monthly share of {', '.join(shares.columns)}.")
