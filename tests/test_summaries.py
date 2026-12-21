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

    df = pd.DataFrame(rows("2026-12-01", 12, 15, "ads") + rows("2026-12-01", 3, 0, "playback") + rows("2026-12-08", 27, 9, "playback") + rows("2026-12-08", 9, 0, "ads"))
    return df.assign(review_id=[str(i) for i in range(len(df))], content="nonton byon macet terus", app_version=None)


C = metrics.compare(frame(), NOW, BEFORE)
FACTS = [metrics.overall(C), *metrics.facts(C)]
GOOD = (
    "Buffering & playback was the main problem, in 60.00% of reviews, up 50.00 points from the week before. Many reviewers said "
    "they couldn't watch Byon Combat 3."
)


def check(text):
    return summaries.problem(text, FACTS, [STORY], NOW, BEFORE)


def test_topics_add_up_to_the_negative_share():
    assert sum(t.now for t in C.topics) == pytest.approx(C.negative.now)
    assert sum(t.change for t in C.topics) == pytest.approx(C.negative.change)


def test_small_changes_are_not_called_clear():
    df = frame()
    few = pd.concat([df[df["day"] == "2026-12-01"], df[df["day"] == "2026-12-08"].iloc[[0, 1, 2, 27, 28]]])
    c = metrics.compare(few, NOW, BEFORE)
    assert c.verdict == "same"
    assert "within the normal ups and downs" in metrics.overall(c).sentence


def test_facts_are_sentences_with_their_numbers():
    assert C.verdict == "worse"
    assert FACTS[0].sentence == "80.00% of reviews were negative, up 30.00 points from 50.00% in week 49."
    assert FACTS[1].sentence == "Clearly more people complained about Buffering & playback (60.00% of reviews, up 50.00 points)."


def test_a_correct_text_passes():
    assert check(GOOD) is None


@pytest.mark.parametrize(
    "old,new,reason",
    [
        ("in 60.00%", "in 61.00%", "unknown number 61.00"),
        ("in 60.00%", "in 60%", "unknown number 60"),
        ("up 50.00 points", "down 50.00 points", "wrong words around 50.00"),
        ("Buffering & playback was", "Login & OTP was", "wrong words around 60.00"),
        ("Byon Combat 3", "Byon Combat 4", "unknown number 4"),
        ("Byon Combat 3", "the Liverpool match", "unknown name Liverpool"),
    ],
)
def test_wrong_texts_are_rejected(old, new, reason):
    assert old in GOOD
    assert check(GOOD.replace(old, new, 1)) == reason


def test_the_page_falls_back_when_the_numbers_changed(tmp_path):
    row = {"grain": "Weekly", "start": "2026-12-07", "facts": summaries.fingerprint(FACTS[1:]), "words": "[]", "text": GOOD, "writer": summaries.WRITER}
    store.save_summaries(pd.DataFrame([row]), tmp_path)
    done = store.load_summaries(tmp_path)
    assert summaries.show(done, frame(), NOW, BEFORE) == summaries.Shown(GOOD, True, [])
    assert not summaries.show(done, frame().iloc[1:-1], NOW, BEFORE).by_ai
