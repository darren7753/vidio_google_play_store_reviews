"""Check the labels and summaries after every nightly run, and fail loudly if something looks wrong.

    uv run python -m scripts.check_quality

GitHub emails the owner when this fails. By then the data is already saved, so nothing is lost.
"""

import re
import sys
from pathlib import Path

import pandas as pd

from vidio_reviews import label, metrics, store, stories, summaries
from vidio_reviews.periods import last_full_day

TEST_SET = Path(__file__).resolve().parent.parent / "labeling" / "test_set.csv"
RECENT = 1000  # newest reviews, where a change in the model or in how people write shows first
# The share of the test set that has to match, a bit under what it was when the labels were made.
LOWEST = {"sentiment": 0.95, "topic": 0.95, "detail": 0.95}
# Texts that can only mean one thing. "Vidio" used to be called negative, and "ok" neutral.
OBVIOUS = {
    "neutral": r"vidio|video|tes+t?|\d+",
    "positive": r"ok|oke|okay|bagus|bagus banget|bagus sekali|mantap|mantul|keren|good|nice|suka|sangat bagus",
    "negative": r"jelek|buruk|sampah|tolol|payah|kecewa|jelek banget|banyak iklan|terlalu banyak iklan|kebanyakan iklan",
}


def check_labels(reviews: pd.DataFrame, labels: pd.DataFrame) -> list[str]:
    found = []
    if labels["review_id"].duplicated().any():
        found.append("some reviews are labeled twice")
    for column, allowed in (("sentiment", {"positive", "neutral", "negative"}), ("topic", set(metrics.TOPICS))):
        if strange := set(labels[column].dropna()) - allowed or labels[column].isna().sum():
            found.append(f"{column} has missing or unknown values: {strange}")
    bad = labels["sentiment"] == "negative"
    known = {topic: {d["key"] for d in details["choices"]} | {"else"} for topic, details in label.DETAILS.items()}
    fits = [detail in known[topic] for topic, detail in zip(labels["topic"][bad], labels["detail"][bad])]
    if not all(fits) or labels["detail"][~bad].notna().any():
        found.append(f"{len(fits) - sum(fits)} negative reviews don't say what exactly is wrong, or others do")
    df = labels.merge(reviews[["review_id", "content", "score"]], on="review_id")
    text = df["content"].str.strip().str.strip(".!,").str.casefold()
    for sentiment, pattern in OBVIOUS.items():
        same = df[text.str.fullmatch(pattern)]
        right = (same["sentiment"] == sentiment).mean()
        if len(same) >= 20 and right < 0.95:
            wrong = text[same.index][same["sentiment"] != sentiment].value_counts().index[:3].tolist()
            found.append(f"only {right:.2%} of clearly {sentiment} short reviews are {sentiment}, for example {wrong}")
    recent = df.sort_values("created_at").tail(RECENT)
    for stars, sentiment in ((1, "positive"), (5, "negative")):
        rated = recent[recent["score"] == stars]
        if len(rated) >= 100 and (share := (rated["sentiment"] == sentiment).mean()) > 0.20:
            found.append(f"{share:.2%} of recent {stars}-star reviews are {sentiment}")
    return found


def agreement(labels: pd.DataFrame, test_set: pd.DataFrame) -> dict[str, float]:
    """How often the labels are one of the right answers. Some reviews can fairly be read two ways.

    An edited review has another text, so its answer no longer counts.
    """
    df = test_set.merge(labels[["review_id", "content_hash", *LOWEST]], on=["review_id", "content_hash"], suffixes=("_right", ""))
    found = {}
    for column in ("sentiment", "topic"):
        known = df.dropna(subset=f"{column}_right")
        found[column] = float(pd.Series([a in b.split("/") for a, b in zip(known[column], known[f"{column}_right"])]).mean())
    # Written as "ads:many/long". The choices depend on the topic, so it only counts if that is the same.
    topic, right = df["detail_right"].str.split(":").str[0], df["detail_right"].str.split(":").str[1]
    same = (df["topic"] == topic) & df["detail"].notna()
    found["detail"] = float(pd.Series([a in b.split("/") for a, b in zip(df["detail"][same], right[same])]).mean())
    return found


def check_summaries(df: pd.DataFrame, done: pd.DataFrame, told: pd.DataFrame, end) -> list[str]:
    todo = summaries.pending(df, done, told, end)
    if not todo:
        return []
    names = ", ".join(f"{job.period.grain} {job.period.name}" for job in todo[:5])
    return [f"{len(todo)} periods have no correct summary, for example {names}"]


def main() -> None:
    reviews, labels = store.load_reviews(), store.load_labels()
    found = check_labels(reviews, labels)
    if todo := len(label.pending(reviews, labels)):
        found.append(f"{todo} reviews have no current label")
    shares = agreement(labels, pd.read_csv(TEST_SET))
    for column, share in shares.items():
        print(f"{column}: {share:.2%} of the test set matches")
        if share < LOWEST[column]:
            found.append(f"{column} matches only {share:.2%} of the test set")
    end = last_full_day(pd.read_parquet(store.DATA_DIR / "app_stats.parquet")["date"].iloc[-1])
    told = stories.tellable(store.load_stories())
    found += check_summaries(metrics.frame(reviews, labels), store.load_summaries(), told, end)
    for text in found:
        print(f"::error::{re.sub(chr(10), ' ', text)}")
    if found:
        sys.exit(1)
    print("Everything looks right")


if __name__ == "__main__":
    main()
