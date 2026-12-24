"""Parquet storage: one file per month (UTC), queried with DuckDB.

Reviewer names, photos and reply texts (which greet reviewers by name) are
deliberately not part of the schema, because this repository is public.
"""

from pathlib import Path

import duckdb
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

REVIEW_TYPES = {
    "review_id": "string",
    "content": "string",
    "score": "int8",
    "thumbs_up": "int32",
    "app_version": "string",
    "created_at": "datetime64[us]",  # UTC; Google moves this when a review is edited
    "replied_at": "datetime64[us]",  # UTC
}

LABEL_TYPES = {
    "review_id": "string",
    "created_at": "datetime64[us]",
    "content_hash": "string",  # tells us when an edited review needs a new label
    "labeler": "string",
    "topic": "string",
    "topic_conf": "float32",
    "sentiment": "string",
    "sentiment_conf": "float32",
    "topic2": "string",  # other topics the review clearly mentions, if any
    "topic2_conf": "float32",
    "topic3": "string",
    "topic3_conf": "float32",
    "detail": "string",  # what exactly is wrong, for negative reviews only (see details.json)
    "detail_conf": "float32",
}

# `words` is JSON: [[word, mentions, usual], ...]. `text` is empty when no text passed the checks.
STORY_COLUMNS = ["grain", "start", "words", "mentions", "text", "writer"]
# `facts` is a fingerprint of the numbers the text was written for.
# `details` is JSON: what people said about each main complaint, and a review to quote.
SUMMARY_COLUMNS = ["grain", "start", "facts", "words", "text", "details", "writer"]


def conform(df: pd.DataFrame, types: dict[str, str] = REVIEW_TYPES) -> pd.DataFrame:
    """Keep only the schema's columns, with fixed types."""
    return df[list(types)].astype(types)


def _load(folder: Path, types: dict[str, str]) -> pd.DataFrame:
    # The exact pattern skips copies such as "2026-01 2.parquet" that iCloud can create.
    files = sorted(folder.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].parquet"))
    if not files:
        return conform(pd.DataFrame(columns=list(types)), types)
    df = duckdb.execute("select * from read_parquet(?, union_by_name = true)", [[str(f) for f in files]]).df()
    return conform(df.reindex(columns=list(types)), types)


def load_reviews(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return _load(data_dir / "reviews", REVIEW_TYPES)


def load_labels(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return _load(data_dir / "labels", LABEL_TYPES)


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["created_at", "review_id"]).reset_index(drop=True)


def upsert_reviews(incoming: pd.DataFrame, data_dir: Path = DATA_DIR) -> dict[str, int]:
    return _upsert(incoming, data_dir / "reviews", REVIEW_TYPES)


def upsert_labels(incoming: pd.DataFrame, data_dir: Path = DATA_DIR) -> dict[str, int]:
    return _upsert(incoming, data_dir / "labels", LABEL_TYPES)


def _upsert(incoming: pd.DataFrame, folder: Path, types: dict[str, str]) -> dict[str, int]:
    """Insert new rows and replace changed ones, rewriting only affected months."""
    existing = _load(folder, types)
    incoming = conform(incoming, types).drop_duplicates("review_id", keep="last")
    merged = pd.concat([existing, incoming]).drop_duplicates("review_id", keep="last")

    folder.mkdir(parents=True, exist_ok=True)
    old = dict(list(existing.groupby(existing["created_at"].dt.strftime("%Y-%m"))))
    new = dict(list(merged.groupby(merged["created_at"].dt.strftime("%Y-%m"))))

    written = 0
    # An edited review can move to a later month, so old months are checked too.
    for month in sorted(old.keys() | new.keys()):
        path = folder / f"{month}.parquet"
        if month not in new:
            path.unlink()
            written += 1
            continue
        rows = _sorted(new[month])
        if month in old and rows.equals(_sorted(old[month])):
            continue
        temp = path.with_suffix(".tmp")
        rows.to_parquet(temp, compression="zstd", index=False)
        temp.replace(path)
        written += 1

    return {
        "total": len(merged),
        "added": len(merged) - len(existing),
        "months_written": written,
    }


def upsert_app_stats(row: dict, data_dir: Path = DATA_DIR) -> None:
    """Store one store-listing snapshot per day."""
    path = data_dir / "app_stats.parquet"
    df = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_parquet(path), df])
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    data_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", index=False)


def load_stories(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = data_dir / "stories.parquet"
    if not path.exists():
        return pd.DataFrame(columns=STORY_COLUMNS).astype({"start": "datetime64[us]", "mentions": "int64"})
    return pd.read_parquet(path)


def save_stories(new: pd.DataFrame, data_dir: Path = DATA_DIR) -> int:
    """Add stories, replacing earlier ones for the same period. Returns the total."""
    old = load_stories(data_dir)
    new = new[STORY_COLUMNS].assign(start=pd.to_datetime(new["start"]).astype("datetime64[us]"))
    df = pd.concat([old, new]) if len(old) else new
    df = df.drop_duplicates(["grain", "start"], keep="last").sort_values(["grain", "start"])
    df.to_parquet(data_dir / "stories.parquet", compression="zstd", index=False)
    return len(df)


def load_summaries(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = data_dir / "summaries.parquet"
    if not path.exists():
        return pd.DataFrame(columns=SUMMARY_COLUMNS).astype({"start": "datetime64[us]"})
    return pd.read_parquet(path).reindex(columns=SUMMARY_COLUMNS)


def save_summaries(new: pd.DataFrame, data_dir: Path = DATA_DIR) -> int:
    old = load_summaries(data_dir)
    new = new[SUMMARY_COLUMNS].assign(start=pd.to_datetime(new["start"]).astype("datetime64[us]"))
    df = pd.concat([old, new]) if len(old) else new
    df = df.drop_duplicates(["grain", "start"], keep="last").sort_values(["grain", "start"])
    df.to_parquet(data_dir / "summaries.parquet", compression="zstd", index=False)
    return len(df)
