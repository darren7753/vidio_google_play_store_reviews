"""Label reviews by hand: `uv run --group label streamlit run labeling/app.py`

Stars and model suggestions are left out on purpose, so they can't sway you.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
LABELS = HERE / "gold_labels.csv"
COLUMNS = ["review_id", "topic", "sentiment"]
TOPICS = json.loads((HERE.parent / "vidio_reviews" / "topics.json").read_text())
SENTIMENTS = [("positive", "Positive", "q"), ("neutral", "Neutral", "w"), ("negative", "Negative", "e")]

st.set_page_config(page_title="Label Vidio reviews", page_icon=":material/label:")

reviews = pd.read_csv(HERE / "gold_reviews.csv", keep_default_na=False)
labels = pd.read_csv(LABELS) if LABELS.exists() else pd.DataFrame(columns=COLUMNS)
todo = reviews[~reviews["review_id"].isin(labels["review_id"])]


def save(df: pd.DataFrame) -> None:
    temp = LABELS.with_suffix(".tmp")
    df.to_csv(temp, index=False)
    temp.replace(LABELS)
    st.session_state.topic = None


def choose(topic: str) -> None:
    st.session_state.topic = topic


def add(review_id: str, topic: str, sentiment: str) -> None:
    if review_id not in set(labels["review_id"]):  # ignore a double key press
        save(pd.DataFrame([*labels.to_dict("records"), dict(zip(COLUMNS, (review_id, topic, sentiment)))]))


st.title("Label Vidio reviews", anchor=False)
st.progress(len(labels) / len(reviews), text=f"{len(labels)} of {len(reviews)} done")

if todo.empty:
    st.success("All done, thank you! The labels are in `labeling/gold_labels.csv`.")
    st.stop()

review = todo.iloc[0]
topic = st.session_state.get("topic")

with st.container(border=True):
    st.text(review["content"])

st.markdown("**1. What is it mainly about?**")
columns = st.columns(3)
for i, t in enumerate(TOPICS):
    columns[i % 3].button(
        t["label"],
        key=t["key"],
        help=t["definition"],
        shortcut=str(i + 1),
        type="primary" if topic == t["key"] else "secondary",
        width="stretch",
        on_click=choose,
        args=(t["key"],),
    )

st.markdown("**2. How does the writer feel?** Judge the text only.")
for column, (key, label, shortcut) in zip(st.columns(3), SENTIMENTS):
    column.button(
        label,
        key=key,
        shortcut=shortcut,
        disabled=topic is None,
        width="stretch",
        on_click=add,
        args=(review["review_id"], topic, key),
    )

with st.container(horizontal=True):
    st.button(
        "Can't tell", key="skip", shortcut="0", type="tertiary",
        on_click=add, args=(review["review_id"], "unclear", "unclear"),
    )
    st.button(
        "Undo last", key="undo", shortcut="z", type="tertiary", icon=":material/undo:",
        disabled=labels.empty, on_click=lambda: save(labels.iloc[:-1]),
    )

with st.expander("How to choose"):
    st.markdown(
        "- Pick the **main** problem. If two fit, choose the one the writer stresses most.\n"
        "- Paid, but the package isn't active: **Payment**. Unhappy about price or having to pay: **Subscription & price**.\n"
        "- The video stutters or won't play: **Buffering & playback**. The app itself fails: **Crashes & app errors**.\n"
        "- A problem that only happens on a TV: **TV & casting**.\n"
        "- General praise or insults with no reason: **Other**."
    )
