"""Daily update: `python -m vidio_reviews.update` (add `--since 2022-12-01` to backfill)."""

import argparse
from datetime import datetime

from vidio_reviews import scrape, store

# Re-reading roughly the last three months picks up edits and late replies.
RECHECK = 2000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", type=datetime.fromisoformat, help="UTC date to read back to")
    args = parser.parse_args()

    since = args.since
    if since is None:
        latest = store.load_reviews()["created_at"].max()
        if latest is None or latest != latest:
            parser.error("no stored reviews yet; pass --since to backfill")
        since = latest.to_pydatetime()

    result = store.upsert_reviews(scrape.fetch_reviews(since, min_count=RECHECK))
    store.upsert_app_stats(scrape.fetch_app_stats())
    print(", ".join(f"{key}={value}" for key, value in result.items()))


if __name__ == "__main__":
    main()
