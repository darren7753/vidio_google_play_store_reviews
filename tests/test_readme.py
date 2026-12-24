from datetime import date

import pandas as pd
import pytest

from scripts import update_readme as r
from vidio_reviews import summaries
from vidio_reviews.periods import Period, all_periods

from test_summaries import DETAILS, GOOD, PERIODS, REVIEWS, frame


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


def test_titles_say_what_is_compared():
    week = Period("Weekly", date(2026, 12, 14), date(2026, 12, 20), date(2026, 12, 20))
    before = Period("Weekly", date(2026, 12, 7), date(2026, 12, 13), date(2026, 12, 13))
    assert r.title(week, before) == "<b>Weekly: Week 51</b> (14 Dec – 20 Dec 2026), compared with week 50 (7 Dec – 13 Dec 2026)"
    month = Period("Monthly", date(2026, 12, 1), date(2026, 12, 20), date(2026, 12, 31))
    same_days = Period("Monthly", date(2026, 11, 1), date(2026, 11, 20), date(2026, 11, 30))
    assert r.title(month, same_days) == (
        "<b>Monthly: Dec 2026, so far</b> (1 Dec – 20 Dec 2026), compared with the same days of Nov 2026 (1 Nov – 20 Nov 2026)"
    )
    day = Period("Daily", date(2026, 12, 20), date(2026, 12, 20), date(2026, 12, 20))
    assert r.title(day, None) == "<b>Daily: 20 Dec 2026</b>"


def test_every_view_shows_its_latest_period():
    df, end = frame(), PERIODS[-1].end
    found = summaries.answers(df, all_periods("Weekly", end), PERIODS[-1])
    done = pd.DataFrame(
        [{"grain": "Weekly", "start": pd.Timestamp(PERIODS[-1].start), "facts": summaries.fingerprint(found), "words": "[]",
          "text": "\n".join(GOOD), "details": DETAILS, "writer": summaries.WRITER}]
    )  # fmt: skip
    block = r.summary_block(df, done, end)
    assert [line.split(":")[0] for line in block.split("\n") if line.startswith("<summary>")] == [
        "<summary><b>Daily", "<summary><b>Weekly", "<summary><b>Monthly", "<summary><b>Quarterly", "<summary><b>Yearly"
    ]  # fmt: skip
    assert block.count("<details open>") == 1 and "<details open>\n<summary><b>Weekly" in block
    assert block.count("<details") == block.count("</details>") == 5
    assert "<b>Monthly: Dec 2026, so far</b>" in block and "the same days of Nov 2026" in block
    weekly = block.split("<b>Weekly")[1].split("<b>Monthly")[0]
    assert "**80.00%**" in weekly and r.BY_CODE not in weekly  # Sahabat-AI's text
    assert f"- **Buffering & playback** (60.00%, up 50.00 pp): mostly buffering, freezing or lag (40.00%, up 40.00 pp); also a black screen or missing sound (15.56%).<br/><em>“{REVIEWS[0]}”</em>" in weekly
    assert "- **The rest:** Ads (20.00%, down 20.00 pp), too many ads." in weekly
    assert block.count(r.BY_CODE) == 4 and block.endswith(r.NOTE)
