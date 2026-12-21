"""One-off import of the April 2023 Excel export (not in the repo: it has names).

    uv run --group legacy python -m scripts.import_legacy path/to/temporary_data.xlsx
"""

import sys

import pandas as pd

from vidio_reviews import store

# The first bulk scrape ran on a laptop in Jakarta (UTC+7) and later rows were
# added by GitHub Actions (UTC). Comparing 5,544 reviews with the live store put
# the switch here. Both kinds are mixed for the next 6.5 hours, but the live
# backfill overwrites every row there that is still on the store.
FIRST_UTC_ROW = pd.Timestamp("2023-03-23 12:25:17")


def main(path: str) -> None:
    raw = pd.read_excel(path, dtype={"content": str}, keep_default_na=False)
    shift = pd.Timedelta(hours=7) * (raw["at"] < FIRST_UTC_ROW).astype(int)
    replied = pd.to_datetime(raw["repliedAt"], errors="coerce")
    df = pd.DataFrame(
        {
            "review_id": raw["reviewId"],
            "content": raw["content"],
            "score": raw["score"],
            "thumbs_up": raw["thumbsUpCount"],
            "app_version": raw["reviewCreatedVersion"].astype(str).replace("empty", None),
            "created_at": raw["at"] - shift,
            "replied_at": replied - shift,
        }
    )
    print(store.upsert_reviews(df))


if __name__ == "__main__":
    main(sys.argv[1])
