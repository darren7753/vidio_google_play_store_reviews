from datetime import date

import pandas as pd
import pytest

from scripts import update_readme as r
from vidio_reviews import summaries
from vidio_reviews.periods import Period, all_periods

from test_summaries import GOOD, PERIODS, frame


def test_every_part_is_in_the_readme():
    text = r.README.read_text()
    for name in ("reviews", "store-rating", "written-rating", "size", "summary"):
        assert f"<!-- {name} -->" in text and f"<!-- /{name} -->" in text


def test_fill_replaces_only_between_markers():
    text = "What <!-- n -->1<!-- /n --> and <!-- n -->1<!-- /n -->.\n<!-- s -->\nold\n<!-- /s -->"
    assert r.fill(text, {"n": "2", "s": "a\nb"}) == "What <!-- n -->2<!-- /n --> and <!-- n -->2<!-- /n -->.\n<!-- s -->\na\nb\n<!-- /s -->"
    with pytest.raises(ValueError):
        r.fill(text, {"missing": "x"})


def test_quotes_cannot_break_the_markdown():
    assert r.markdown_safe("costs $5 *now* <b>") == r"costs \$5 \*now\* \<b\>"


def test_shares_and_topics_are_bold():
    text = r.highlight("Ads rose 3.10 pp to 12.50%, and Ads again, in 2026.")
    assert text == "**Ads** rose **3.10 pp** to **12.50%**, and Ads again, in 2026."


def test_week_title():
    week = Period("Weekly", date(2026, 12, 14), date(2026, 12, 20), date(2026, 12, 20))
    before = Period("Weekly", date(2026, 12, 7), date(2026, 12, 13), date(2026, 12, 13))
    assert r.week_title(week, before) == "Week 51, 14 Dec – 20 Dec 2026, compared with week 50"
    assert r.week_title(week, None) == "Week 51, 14 Dec – 20 Dec 2026"


def test_summary_says_who_wrote_it():
    df, end = frame(), PERIODS[-1].end
    found = summaries.answers(df, all_periods("Weekly", end), PERIODS[-1])
    done = pd.DataFrame(
        [{"grain": "Weekly", "start": pd.Timestamp(PERIODS[-1].start), "facts": summaries.fingerprint(found), "words": "[]",
          "text": "\n".join(GOOD), "writer": summaries.WRITER}]
    )  # fmt: skip
    by_ai = r.summary_block(df, done, end)
    assert r.BY_AI in by_ai and "**Is it better or worse?**" in by_ai and "**80.00%**" in by_ai
    by_code = r.summary_block(df, done.iloc[0:0], end)
    assert r.BY_CODE in by_code and r.BY_AI not in by_code
