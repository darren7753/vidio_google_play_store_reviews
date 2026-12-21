"""Search and read the reviews themselves."""

import pandas as pd
import streamlit as st

from dashboard import data, ui

SHOWN = 1000
NO_LABEL = "Not labeled yet"
reviews, view = ui.current()

day = st.session_state.get("r_day")
SCOPES = {"now": view.now.title[0].upper() + view.now.title[1:]}
if view.before:
    SCOPES["before"] = view.before.heading
SCOPES["all"] = "Since 2023"
if st.session_state.get("r_scope") not in SCOPES:
    st.session_state["r_scope"] = "now"
scope = st.session_state["r_scope"]
if day:
    rows = reviews[reviews["day"] == pd.Timestamp(day)]
elif scope == "all":
    rows = reviews
else:
    rows = data.within(reviews, view.now if scope == "now" else view.before)


def clear_filters() -> None:
    for key, empty in {"r_q": "", "r_topics": [], "r_sentiments": [], "r_stars": [], "r_release": None, "r_day": None}.items():
        st.session_state[key] = empty


if not day:
    st.pills("Search in", list(SCOPES), required=True, format_func=SCOPES.get, key="r_scope")

with st.container(horizontal=True, vertical_alignment="center"):
    query = st.text_input(
        "Search", key="r_q", placeholder="Search the reviews, for example: buffering", type="search", live=True,
        icon=":material/search:", label_visibility="collapsed", width=340,
    )  # fmt: skip
    with st.popover("Filters", icon=":material/tune:"):
        topics = st.pills(
            "Topics", list(data.TOPICS), selection_mode="multi", format_func=data.TOPIC_LABELS.get, key="r_topics",
            help="Includes reviews that only mention the topic besides their main one.",
        )  # fmt: skip
        sentiments = st.pills(
            "Sentiment", list(data.SENTIMENTS), selection_mode="multi", format_func=data.SENTIMENTS.get, key="r_sentiments"
        )
        stars = st.pills("Stars", [1, 2, 3, 4, 5], selection_mode="multi", key="r_stars")
        options = sorted(rows["release"].dropna().unique(), key=lambda v: [int(p) for p in v.split(".")], reverse=True)
        if st.session_state.get("r_release") not in options:
            st.session_state["r_release"] = None
        release = st.selectbox("Release", options, index=None, key="r_release", placeholder="Any release")
    if any((query, topics, sentiments, stars, release, day)):
        st.button("Clear", icon=":material/close:", type="tertiary", on_click=clear_filters)

if query:
    rows = rows[rows["content"].str.contains(query, case=False, regex=False, na=False)]
if topics:
    rows = rows[rows[["topic", "topic2", "topic3"]].isin(topics).any(axis=1)]
if sentiments:
    rows = rows[rows["sentiment"].isin(sentiments)]
if stars:
    rows = rows[rows["score"].isin(stars)]
if release:
    rows = rows[rows["release"] == release]

active = [f"written on {ui.nice_date(day)}"] if day else []
active += [data.TOPIC_LABELS[t] for t in topics] + [data.SENTIMENTS[s] for s in sentiments]
active += [f"{s}★" for s in sorted(stars)] + ([f"release {release}"] if release else [])

with st.container(horizontal=True, vertical_alignment="center"):
    shown = f", showing the newest {SHOWN:,}" if len(rows) > SHOWN else ""
    st.markdown(f"**{len(rows):,} review{'' if len(rows) == 1 else 's'}**{shown}" + (f" · {' · '.join(active)}" if active else ""))
    if len(rows):
        st.download_button(
            "Download CSV",
            lambda: rows.drop(columns=["day"]).to_csv(index=False).encode("utf-8-sig"),
            file_name="vidio_reviews.csv",
            mime="text/csv",
            icon=":material/download:",
            type="tertiary",
            on_click="ignore",
        )

if rows.empty:
    st.info("No reviews match. Try removing a filter or searching in more time.", icon=":material/search_off:")
    st.stop()

page = rows.head(SHOWN).reset_index(drop=True)
table = pd.DataFrame(
    {
        "open": ":material/side_navigation: Open",
        "written_at": page["written_at"],
        "score": page["score"],
        "content": page["content"],
        "topics": [ui.topic_list(r) for r in page.itertuples()],
        "sentiment": [[data.SENTIMENTS.get(s, NO_LABEL)] for s in page["sentiment"]],
        "sentiment_conf": page["sentiment_conf"] * 100,
        "topic_conf": page["topic_conf"] * 100,
        "thumbs_up": page["thumbs_up"],
        "release": page["release"],
    }
)
st.dataframe(
    table,
    hide_index=True,
    height=620 if len(table) > 18 else "content",  # 18 rows fit, longer lists scroll
    column_config={
        "open": st.column_config.ButtonColumn("", type="tertiary", key="open_review", pinned=True, help="Read the full review"),
        "written_at": st.column_config.DatetimeColumn("Written", format="D MMM YYYY, HH:mm", help="Jakarta time"),
        "score": st.column_config.NumberColumn("Stars", format="%d ★", width="small"),
        "content": st.column_config.TextColumn("Review", width="large"),
        "topics": st.column_config.MultiselectColumn(
            "Topics", options=list(data.TOPIC_LABELS.values()), color="gray", help="The first one is the main topic"
        ),
        "sentiment": st.column_config.MultiselectColumn(
            "Sentiment",
            options=[*data.SENTIMENTS.values(), NO_LABEL],
            color=[*ui.SENTIMENT_CHIPS.values(), "gray"],
        ),
        "sentiment_conf": st.column_config.NumberColumn(
            "Sentiment confidence", format="%.2f%%", help="How sure Sahabat-AI was of the sentiment. It can be sure and still wrong."
        ),
        "topic_conf": st.column_config.NumberColumn(
            "Topic confidence", format="%.2f%%", help="How sure Sahabat-AI was of the main topic. It can be sure and still wrong."
        ),
        "thumbs_up": st.column_config.NumberColumn("Helpful", help="People who found it helpful"),
        "release": st.column_config.TextColumn("Release"),
    },
)
if click := st.session_state.get("open_review"):
    ui.review_drawer(page.loc[click.row].to_dict())
