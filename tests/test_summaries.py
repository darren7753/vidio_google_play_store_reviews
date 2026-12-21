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


PERIODS = [Period("Weekly", d, e, e) for d, e in ((BEFORE.start, BEFORE.end), (NOW.start, NOW.end))]
C = metrics.compare(frame(), NOW, BEFORE)
FOUND = summaries.answers(frame(), PERIODS, NOW)
JOB = summaries.Job(NOW, BEFORE, FOUND, (STORY,))
GOOD = [
    "It got worse: 80.00% of reviews were negative, up 30.00 pp from 50.00% in week 49.",
    "There isn't enough history yet to see a trend.",
    "Buffering & playback was the main problem, in 60.00% of reviews, up 50.00 pp.",
    "Reviewers said they couldn't watch Byon Combat 3.",
]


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
    assert FOUND[0][0].sentence == "80.00% of reviews were negative, up 30.00 pp from 50.00% in week 49."
    assert FOUND[2][0].sentence == "Clearly more people complained about Buffering & playback (60.00% of reviews, up 50.00 pp)."


@pytest.mark.parametrize("shares,start", [((40, 40, 40, 40, 70, 70, 70, 70), "Yes, negative reviews are rising"), ((50,) * 8, "No, negative reviews are steady")])
def test_trend_compares_the_last_four_with_the_four_before(shares, start):
    weeks = [Period("Weekly", d.date(), (d + pd.Timedelta(days=6)).date(), (d + pd.Timedelta(days=6)).date()) for d in pd.date_range("2026-01-05", periods=8, freq="7D")]
    rows = [(pd.Timestamp(w.start), "negative" if i < share else "positive") for w, share in zip(weeks, shares) for i in range(100)]
    rate = metrics.direction(pd.DataFrame(rows, columns=["day", "sentiment"]), weeks, weeks[-1])
    assert metrics.trend_fact(rate, "Weekly").sentence.startswith(start)


def test_a_correct_text_passes():
    assert summaries.problem(GOOD, JOB) is None
    assert summaries.split("1: a\n2: b\n\n3: c\n4: d") == ["a", "b", "c", "d"]
    assert summaries.split("1: a\n2: b") == []


@pytest.mark.parametrize(
    "line,old,new,reason",
    [
        (0, "80.00%", "81.00%", "1: unknown number 81.00"),
        (0, "80.00%", "80%", "1: unknown number 80"),
        (0, "up 30.00", "down 30.00", "1: wrong words around 30.00"),
        (0, "were negative", "were positive", "1: wrong words around 80.00"),
        (0, "80.00% of reviews were negative", "Reviews were more negative", "1: left out 80.00"),
        (2, "Buffering & playback", "Login & OTP", "3: wrong words around 60.00"),
        (2, "60.00%", "80.00%", "3: unknown number 80.00"),  # right number, wrong question
        (3, "Byon Combat 3", "Byon Combat 4", "4: unknown number 4"),
        (3, "Byon Combat 3", "the Liverpool match", "4: unknown name Liverpool"),
    ],
)
def test_wrong_texts_are_rejected(line, old, new, reason):
    assert old in GOOD[line]
    text = [t.replace(old, new) if i == line else t for i, t in enumerate(GOOD)]
    assert summaries.problem(text, JOB) == reason


def test_the_page_falls_back_when_the_numbers_changed(tmp_path):
    row = {"grain": "Weekly", "start": "2026-12-07", "facts": summaries.fingerprint(FOUND), "words": "[]", "text": "\n".join(GOOD), "writer": summaries.WRITER}
    store.save_summaries(pd.DataFrame([row]), tmp_path)
    done = store.load_summaries(tmp_path)
    shown = summaries.show(done, frame(), PERIODS, NOW)
    assert shown.by_ai and [a for _, a in shown.answers] == GOOD
    assert not summaries.show(done, frame().iloc[1:-1], PERIODS, NOW).by_ai


def test_every_period_with_other_numbers_is_written_again_newest_first(tmp_path):
    df = frame()
    told = store.load_stories(tmp_path)
    jobs = summaries.pending(df, store.load_summaries(tmp_path), told, date(2026, 12, 13))
    ends = [job.period.end for job in jobs]
    assert ends == sorted(ends, reverse=True)
    done = pd.DataFrame(
        [{"grain": j.period.grain, "start": pd.Timestamp(j.period.start), "facts": summaries.fingerprint(j.answers), "words": "[]", "text": "x", "writer": summaries.WRITER} for j in jobs]
    )
    assert summaries.pending(df, done, told, date(2026, 12, 13)) == []
    edited = df.assign(day=df["day"].where(df["review_id"] != "0", pd.Timestamp("2026-12-02")))
    again = {(j.period.grain, j.period.start) for j in summaries.pending(edited, done, told, date(2026, 12, 13))}
    assert ("Daily", date(2026, 12, 1)) in again and ("Yearly", date(2026, 1, 1)) not in again
