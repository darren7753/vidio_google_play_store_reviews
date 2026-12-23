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
    assert summaries.split('1: a\n2: b\n3: c\n4: a show called "Algojo"')[3] == "a show called Algojo"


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
        (2, "up 50.00 pp", "up 50.00 pp from the four weeks before", "3: compares with the wrong period"),
        (2, "in 60.00% of reviews, up 50.00 pp", "rising from 10.00% to 60.00%", None),
        (2, "in 60.00% of reviews, up 50.00 pp", "rising from 12.00% to 60.00%", "3: unknown number 12.00"),
        (0, "It got worse", "It improved", "1: says the opposite"),
        (3, "Reviewers said", "They said the app has porn, and reviewers said", "4: crude word porn"),
        (3, "Reviewers said they couldn't watch Byon Combat 3.", "They couldn't watch what they had paid for. Some couldn't watch what they had paid for.", "4: repeats itself"),
        (0, "80.00%", "80.00", "1: no unit after 80.00"),
        (0, "80.00% of reviews were negative", "80.00% of reviews were negative in week 50", None),
        (0, "80.00% of reviews were negative", "80.00% of reviews were negative in week 49", "1: puts 80.00 in the wrong period"),
        (0, "50.00% in week 49", "50.00% in week 50", "1: puts 50.00 in the wrong period"),
        (0, "up 30.00 pp from 50.00% in week 49", "up 30.00 pp from week 49", None),
        (0, "80.00% of reviews were negative, up", "80.00% of reviews were negative compared with 50.00% in week 49, up", None),
        (2, "in 60.00% of reviews, up", "in 60.00% of reviews in week 49, up", "3: puts 60.00 in the wrong period"),
        (2, "in 60.00% of reviews, up 50.00 pp", "rising from 10.00% in week 50 to 60.00%", "3: puts 10.00 in the wrong period"),
        (0, "It got worse", "It got worse today", "1: says today"),
        (3, "Reviewers said", "About Payment & access, reviewers said", "4: repeats a topic name"),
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


def small_change():
    c = metrics.overall(metrics.Comparison(**(C.__dict__ | {"negative": metrics.Rate("negative", 27, 80.0, 70.0, False)})))
    return summaries.Job(NOW, BEFORE, ((c,), *FOUND[1:]), (STORY,))


@pytest.mark.parametrize(
    "line,reason",
    [
        ("Negative reviews were up 10.00 pp to 80.00%, within the normal ups and downs.", None),
        ("Negative reviews rose sharply to 80.00%, within the normal ups and downs.", "1: says sharply about a change that could be chance"),
        ("Negative reviews were up 10.00 pp to 80.00%.", "1: leaves out that it could be chance"),
    ],
)
def test_a_change_that_could_be_chance_is_not_called_big(line, reason):
    assert summaries.problem([line, *GOOD[1:]], small_change()) == reason


def test_a_share_of_an_unfinished_month_is_not_put_in_the_month_before():
    month = Period("Monthly", date(2026, 12, 1), date(2026, 12, 21), date(2026, 12, 31))
    before = Period("Monthly", date(2026, 11, 1), date(2026, 11, 21), date(2026, 11, 30))
    job = summaries.Job(month, before, FOUND, ())
    for text, wrong in (
        ("Up 30.00 pp to 80.00% of reviews in the same days of Nov 2026.", "80.00"),
        ("Up 30.00 pp to 80.00% of reviews in November.", "80.00"),
        ("Up 30.00 pp to 80.00% of reviews, from 50.00% in the same days of Nov 2026.", None),
        ("Up from 50.00% in November 2026 to 80.00% in Dec 2026.", None),
        ("Up from 50.00% in December to 80.00%.", "50.00"),
    ):
        assert summaries._wrong_period(text, FOUND[0], job) == wrong


def test_the_first_period_is_not_compared():
    first = summaries.Job(NOW, None, ((metrics.Fact("80.00% of 45 reviews were negative.", (metrics.Number("80.00", "negative"),)),), *FOUND[1:]), (STORY,))
    assert summaries.problem(["80.00% of reviews were negative.", *GOOD[1:]], first) is None
    assert summaries.problem(["It was worse than usual: 80.00% of reviews were negative.", *GOOD[1:]], first) == "1: compares with nothing"


def test_dates_of_the_period_are_not_unknown_numbers():
    for day in ("7 December 2026", "13 Dec", "December 7, 2026"):
        assert summaries.problem([f"On {day}, " + GOOD[0].replace("It got worse", "it got worse"), *GOOD[1:]], JOB) is None
    assert summaries.problem([GOOD[0].replace("week 49", "14 December"), *GOOD[1:]], JOB) == "1: unknown number 14"


def test_numbers_belong_to_the_topic_before_them_and_days_to_no_topic():
    ads, content = "Ads (17.27% of reviews, up 5.73 pp)", "Content (7.17% of reviews, down 4.37 pp)"
    numbers = [metrics.Number("17.27", "topic", topic="Ads"), metrics.Number("5.73", "topic", True, "Ads")]
    numbers += [metrics.Number("7.17", "topic", topic="Content"), metrics.Number("4.37", "topic", False, "Content"), metrics.Number("69", "day")]
    fact = (metrics.Fact("", tuple(numbers)),)
    assert summaries.line_problem(f"More people complained about {ads}, fewer about {content} and Login & OTP.", fact, "") is None
    assert summaries.line_problem(f"Fewer people complained about {content.replace('7.17', '17.27')}.", fact, "") == "wrong words around 17.27"
    assert summaries.line_problem("One day had 69 negative reviews.", fact, "") is None
    assert summaries.line_problem("One day, 69 negative reviews mentioned this issue.", fact, "") == "wrong words around 69"
    assert summaries.line_problem("One day, 69 negative reviews were about crashes and app errors.", fact, "") == "wrong words around 69"


def test_a_rejected_text_is_sent_back_with_the_reason():
    class Model:
        prompts = []

        def complete(self, body):
            self.prompts.append(body["prompt"])
            text = GOOD if len(self.prompts) > 1 else [GOOD[0].replace("80.00", "81.00"), *GOOD[1:]]
            return {"content": "\n".join(f"{i}: {t}" for i, t in enumerate(text, 1))}

    model = Model()
    text, failed = summaries.write(model, JOB)
    assert text == "\n".join(GOOD) and len(failed) == 1
    assert "unknown number 81.00" not in model.prompts[0] and "unknown number 81.00" in model.prompts[1]
    assert "use only numbers from the facts" in model.prompts[1]


def test_a_sentence_that_starts_with_a_date_is_checked_on_its_own():
    number = (metrics.Fact("", (metrics.Number("60.00", "topic", topic="Ads"), metrics.Number("70", "day"), metrics.Number("8", "other"))),)
    line = "The biggest complaint was Ads, in 60.00% of reviews. 8 Dec stood out, with 70 negative reviews."
    job = summaries.Job(Period("Daily", date(2026, 12, 8), date(2026, 12, 8), date(2026, 12, 8)), None, FOUND, ())
    assert summaries.line_problem(summaries._without_dates(line, job), number, "") is None
