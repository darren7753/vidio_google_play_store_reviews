from datetime import date

import pandas as pd
import pytest

from vidio_reviews import metrics, store, summaries
from vidio_reviews.periods import Period

NOW = Period("Weekly", date(2026, 12, 7), date(2026, 12, 13), date(2026, 12, 13))
BEFORE = Period("Weekly", date(2026, 11, 30), date(2026, 12, 6), date(2026, 12, 6))
STORY = "People were unhappy about not being able to watch Byon Combat 3."


def frame():
    def rows(day, bad, good, topic):
        base = {"day": pd.Timestamp(day), "topic2": None, "topic3": None}
        return [base | {"score": 1, "sentiment": "negative", "topic": topic}] * bad + [
            base | {"score": 5, "sentiment": "positive", "topic": "other"}
        ] * good

    df = pd.DataFrame(rows("2026-12-01", 4, 6, "ads") + rows("2026-12-08", 9, 3, "playback") + rows("2026-12-08", 3, 0, "ads"))
    return df.assign(review_id=[str(i) for i in range(len(df))], content="nonton byon macet terus", app_version=None)


FACTS = metrics.facts(frame(), NOW, BEFORE)
GOOD = (
    "In week 50, people wrote 15 reviews, 50.00% more than in week 49, and the average rating fell by 1.60 to 1.80 stars. "
    "The share of negative reviews rose by 40.00 points to 80.00%. The biggest complaint was Buffering & playback, at 75.00% of "
    "negative reviews, and many reviewers said they couldn't watch Byon Combat 3."
)


def check(text):
    return summaries.problem(text, FACTS, [STORY], NOW, BEFORE)


def test_facts_are_sentences_with_their_numbers():
    assert FACTS[0].sentence == "People wrote 15 reviews, 50.00% more than week 49, and gave 1.80 stars on average (down 1.60)."
    assert FACTS[1].sentence == "80.00% of the reviews were negative, up 40.00 points."


def test_a_correct_text_passes():
    assert check(GOOD) is None


@pytest.mark.parametrize(
    "old,new,reason",
    [
        ("80.00%", "81.00%", "unknown number 81.00"),
        ("80.00%", "80%", "unknown number 80"),
        ("negative reviews rose by 40.00", "negative reviews fell by 40.00", "wrong words around 40.00"),
        ("rating fell by", "rating rose by", "wrong words around 1.60"),
        ("share of negative reviews rose", "share of positive reviews rose", "wrong words around 80.00"),
        ("was Buffering & playback, at", "was Ads, at", "wrong words around 75.00"),
        ("Byon Combat 3", "Byon Combat 4", "unknown number 4"),
        ("Byon Combat 3", "the Liverpool match", "unknown name Liverpool"),
        ("15 reviews, ", "reviews, ", "left out reviews"),
    ],
)
def test_wrong_texts_are_rejected(old, new, reason):
    assert old in GOOD
    assert check(GOOD.replace(old, new)) == reason


def test_the_page_falls_back_when_the_numbers_changed(tmp_path):
    row = {"grain": "Weekly", "start": "2026-12-07", "facts": summaries.fingerprint(FACTS), "words": "[]", "text": GOOD, "writer": summaries.WRITER}
    store.save_summaries(pd.DataFrame([row]), tmp_path)
    done = store.load_summaries(tmp_path)
    assert summaries.show(done, frame(), NOW, BEFORE) == summaries.Shown(GOOD, True, [])
    later = summaries.show(done, frame().iloc[1:-1], NOW, BEFORE)
    assert not later.by_ai and later.text.startswith("People wrote 14 reviews")
