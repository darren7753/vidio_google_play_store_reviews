"""One complaint at a time: how common it is, where it's going, and what people say."""

import pandas as pd
import streamlit as st

from dashboard import charts, data, ui

reviews, view = ui.current()
c = data.compare(reviews, view.now, view.before)
if c is None or not c.negative.count:
    st.info("No negative reviews in this period.")
    st.stop()
bad = data.negative(data.within(reviews, view.now))
trends = data.topic_trend(reviews, view)

table = pd.DataFrame(
    {
        "topic": [data.TOPIC_LABELS[t.name] for t in c.topics],
        "now": [t.now for t in c.topics],
        "change": [None if t.change is None else round(t.change, 2) + 0.0 for t in c.topics],
        "clear": [["Clearly up"] if t.clear and t.change > 0 else ["Clearly down"] if t.clear else [] for t in c.topics],
        "trend": [trends[t.name].round(2).tolist() for t in c.topics],
    }
)
note = ""
if c.before is None:
    table = table.drop(columns=["change", "clear"])
elif not any(t.clear for t in c.topics):
    table = table.drop(columns="clear")
    note = f" None of the changes {view.versus.replace('vs.', 'from')} is clear, so they could easily be chance."
st.caption(f"Share of all reviews that complain about each topic. Pick one to look closer.{note}")


def paint(change: float) -> str:
    return "" if pd.isna(change) or not change else f"color: {charts.color('negative' if change > 0 else 'positive')}"


picked = st.dataframe(
    table.style.map(paint, subset=["change"]) if "change" in table else table,
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row-required",
    selection_default={"selection": {"rows": [0]}},
    key="topic_table",
    column_config={
        "topic": st.column_config.TextColumn("Complaint", width="medium"),
        "now": st.column_config.ProgressColumn(
            view.now.title[0].upper() + view.now.title[1:], format="%.2f%%", min_value=0, max_value=float(table["now"].max()), color="blue"
        ),
        "change": st.column_config.NumberColumn("Change", format="%+.2f pp", help=view.versus),
        "clear": st.column_config.MultiselectColumn(
            "Is it clear?", options=["Clearly up", "Clearly down"], color=["red", "green"],
            help="Empty means the change could easily be chance.",
        ),
        "trend": st.column_config.LineChartColumn(view.trend_name, y_min=0, color="blue", width="medium"),
    },
)  # fmt: skip
topic = c.topics[picked.selection.rows[0] if picked.selection.rows else 0]
name = data.TOPIC_LABELS[topic.name]

st.subheader(name, anchor=False)
left, right = st.columns([3, 2])
with left:
    box, _ = ui.card(
        "Is it a trend?",
        f"Share of all reviews. {view.trend_name}. The dashed line is the average, {trends[topic.name].mean():.2f}%.",
    )
    with box:
        ui.chart(
            charts.trend(trends[topic.name], view.ticks, name, view.trend.index(view.now), number="%.2f%%", axis="{value}%"),
            f"{name} as a share of all reviews, {topic.now:.2f}% in {view.now.title}.",
        )
with right:
    box, _ = ui.card("What exactly goes wrong?", f"Share of all reviews, {view.now.title}")
    with box:
        parts = c.details[topic.name]
        if not parts:
            st.info("These reviews don't say what exactly goes wrong.")
        else:
            names = [data.DETAIL_LABELS[topic.name, p.name] for p in parts]
            exact = pd.Series([p.now for p in parts], index=[n[0].upper() + n[1:] for n in names])
            ui.chart(charts.bars(exact, "Share", number="%.2f%%"), f"Most common: {names[0]}, {parts[0].now:.2f}% of all reviews.")

left, right = st.columns([3, 2])
with left:
    box, controls = ui.card("What are people saying?", "The reviews other people found most helpful")
    if topic.count and controls.button(f"Read all {topic.count:,}", icon=":material/arrow_forward:", type="tertiary"):
        ui.show_reviews(topics=[topic.name], sentiments=["negative"])
    with box:
        found = data.most_helpful(bad, topic.name, 4)
        if found.empty:
            st.info("No longer reviews about this in this period.")
        ui.quotes(found)
with right:
    box, _ = ui.card("What else do they mention?", f"Other complaints in the same reviews, {view.now.title}")
    with box:
        others = data.mentioned_with(bad, topic.name)
        if others.empty:
            st.info("These reviews don't mention any other complaint.")
        else:
            others = others.rename(data.TOPIC_LABELS)
            ui.chart(charts.bars(others, "Reviews", number="%.0f"), f"{others.index[0]} comes up most with {name}.")
