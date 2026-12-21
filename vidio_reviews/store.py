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


def conform(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the schema's columns, with fixed types."""
    return df[list(REVIEW_TYPES)].astype(REVIEW_TYPES)


def load_reviews(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    files = sorted((data_dir / "reviews").glob("*.parquet"))
    if not files:
        return conform(pd.DataFrame(columns=list(REVIEW_TYPES)))
    df = duckdb.execute("select * from read_parquet(?)", [[str(f) for f in files]]).df()
    return conform(df)


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["created_at", "review_id"]).reset_index(drop=True)


def upsert_reviews(incoming: pd.DataFrame, data_dir: Path = DATA_DIR) -> dict[str, int]:
    """Insert new reviews and replace changed ones, rewriting only affected months."""
    existing = load_reviews(data_dir)
    incoming = conform(incoming).drop_duplicates("review_id", keep="last")
    merged = pd.concat([existing, incoming]).drop_duplicates("review_id", keep="last")

    folder = data_dir / "reviews"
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
