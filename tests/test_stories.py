from datetime import date

import pandas as pd
import pytest

from vidio_reviews import store, stories
from vidio_reviews.periods import Period

WEEK = Period("Weekly", date(2026, 10, 19), date(2026, 10, 25), date(2026, 10, 25))
SOURCES = ["nonton persija ngelag terus", "Persija kok macet", "piala dunia ga ada", "piala dunia mana", "byon combat 3 lag"]
GOOD = "People were unhappy that the Persija match kept buffering, and they couldn't find the World Cup."


def reviews():
    usual = pd.DataFrame({"day": pd.date_range("2026-05-01", "2026-10-18").repeat(4), "content": "sering macet bagus"})
    week = pd.DataFrame({"day": pd.Timestamp("2026-10-21"), "content": ["persija macet"] * 6 + ["macet"] * 10 + ["tolol"] * 9})
    return pd.concat([usual, week], ignore_index=True)


def test_finds_words_that_suddenly_became_common():
    found = stories.standout_words(reviews(), WEEK)
    assert [(w.word, w.mentions) for w in found] == [("persija", 6)]
    assert len(stories.reviews_about(reviews(), WEEK, found)) == 6


def test_needs_history_to_know_what_is_usual():
    assert stories.standout_words(reviews().tail(25), WEEK) == []


@pytest.mark.parametrize(
    "text,reason",
    [
        (GOOD, None),
        (GOOD.replace("Persija", "Barcelona"), "name not in the reviews: Barcelona"),
        (GOOD.replace("Persija", "Byon Combat 3"), None),
        (GOOD.replace("Persija", "Byon Combat 9"), "has a number"),
        (GOOD.replace("People", "40 people"), "has a number"),
        (GOOD[:-1], "not finished"),
        ("NOTHING", "nothing"),
    ],
)
def test_checks(text, reason):
    assert stories.problem(text, SOURCES) == reason


def test_tidy_removes_quotes_and_stiff_openings():
    assert stories.tidy('These people liked "Asmara Gen Z".') == "People liked Asmara Gen Z."


def test_pending_skips_done_old_and_unfinished_periods(tmp_path):
    end = date(2026, 10, 25)
    none = store.load_stories(tmp_path)
    found = stories.pending(reviews(), none, end)
    assert [(p.grain, p.start) for p, _ in found] == [("Weekly", WEEK.start), ("Daily", date(2026, 10, 21))]
    row = {"grain": "Weekly", "start": "2026-10-19", "words": "[]", "mentions": 6, "text": GOOD, "writer": stories.WRITER}
    assert store.save_stories(pd.DataFrame([row]), tmp_path) == 1
    left = stories.pending(reviews(), store.load_stories(tmp_path), end)
    assert [p.grain for p, _ in left] == ["Daily"]
    assert stories.pending(reviews(), none, date(2026, 12, 19)) == []


@pytest.mark.parametrize("word", ["patah2", "patah-patah", "pulsa"])
def test_indonesian_words_are_not_left_in(word):
    text = f"People were unhappy that the Persija match was {word} all the time."
    assert stories.problem(text, [*SOURCES, f"nonton bola {word}"]).startswith("not translated")
