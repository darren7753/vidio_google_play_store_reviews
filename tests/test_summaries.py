import json
import math
from datetime import date

import pandas as pd
import pytest

from vidio_reviews import metrics, store, summaries
from vidio_reviews.periods import Period

NOW = Period("Weekly", date(2026, 12, 7), date(2026, 12, 13), date(2026, 12, 13))
BEFORE = Period("Weekly", date(2026, 11, 30), date(2026, 12, 6), date(2026, 12, 6))
REVIEWS = ("nonton Byon Combat 3 macet terus padahal wifi kencang", "siaran Byon Combat 3 hitam, cuma ada suara")


def frame():
    def rows(day, bad, good, topic, detail=None):
        base = {"day": pd.Timestamp(day), "topic2": None, "topic3": None, "detail": detail}
        return [base | {"score": 1, "sentiment": "negative", "topic": topic}] * bad + [
            base | {"score": 5, "sentiment": "positive", "topic": "other"}
        ] * good

    df = pd.DataFrame(
        rows("2026-12-01", 12, 15, "ads", "many") + rows("2026-12-01", 3, 0, "playback", "black") + rows("2026-12-08", 18, 9, "playback", "buffering")
        + rows("2026-12-08", 7, 0, "playback", "black") + rows("2026-12-08", 2, 0, "playback", "else") + rows("2026-12-08", 9, 0, "ads", "many")
    )
    return df.assign(review_id=[str(i) for i in range(len(df))], content="nonton byon macet terus", app_version=None)


PERIODS = [Period("Weekly", d, e, e) for d, e in ((BEFORE.start, BEFORE.end), (NOW.start, NOW.end))]
C = metrics.compare(frame(), NOW, BEFORE)
FOUND = summaries.answers(frame(), PERIODS, NOW)
PLAYBACK = summaries.Complaint("playback", "buffering, freezing or lag", REVIEWS)
JOB = summaries.Job(NOW, BEFORE, FOUND, (PLAYBACK,))
GOOD = [
    "Worse: 80.00% of reviews were negative, up 30.00 pp from 50.00% in week 49.",
    "There isn't enough history yet to see a trend.",
    "Buffering & playback was the main problem, in 60.00% of reviews, up 50.00 pp. 8 Dec stood out, with 36 negative reviews instead of the usual 0.00.",
]
DETAILS = json.dumps([{"topic": "playback", "quote": REVIEWS[0]}])


def test_topics_add_up_to_the_negative_share():
    assert sum(t.now for t in C.topics) == pytest.approx(C.negative.now)
    assert sum(t.change for t in C.topics) == pytest.approx(C.negative.change)


def test_small_changes_are_not_called_clear():
    df = frame()
    few = pd.concat([df[df["day"] == "2026-12-01"], df[df["day"] == "2026-12-08"].iloc[[0, 1, 2, 18, 19]]])
    c = metrics.compare(few, NOW, BEFORE)
    assert c.verdict == "same"
    assert "within the normal ups and downs" in metrics.overall(c).sentence


def test_facts_are_sentences_with_their_numbers():
    assert C.verdict == "worse"
    assert FOUND[0][0].sentence == "Worse: 80.00% of reviews were negative, up 30.00 pp from 50.00% in week 49."
    assert FOUND[2][0].sentence == "Clearly more people complained about Buffering & playback (60.00% of reviews, up 50.00 pp)."


@pytest.mark.parametrize("shares,start", [((40, 40, 40, 40, 70, 70, 70, 70), "Yes, negative reviews are rising"), ((50,) * 8, "No, negative reviews are steady"), ((50,) * 4 + (53,) * 4, "No clear trend: 53.00%")])
def test_trend_compares_the_last_four_with_the_four_before(shares, start):
    weeks = [Period("Weekly", d.date(), (d + pd.Timedelta(days=6)).date(), (d + pd.Timedelta(days=6)).date()) for d in pd.date_range("2026-01-05", periods=8, freq="7D")]
    rows = [(pd.Timestamp(w.start), "negative" if i < share else "positive") for w, share in zip(weeks, shares) for i in range(100)]
    rate = metrics.direction(pd.DataFrame(rows, columns=["day", "sentiment"]), weeks, weeks[-1])
    assert metrics.trend_fact(rate, "Weekly").sentence.startswith(start)


def test_a_correct_text_passes():
    assert summaries.problem("\n".join(GOOD), DETAILS, JOB) is None
    assert summaries.problem("\n".join(GOOD[:2]), DETAILS, JOB) == "not three lines"
    assert summaries.split("1: a\n2: b\n\n3: c") == ["a", "b", "c"]
    assert summaries.split("1: a\n3: c") == ["a", None, "c"]
    assert summaries.split('1: a\n2: b\n3: a show called "Algojo"')[2] == "a show called Algojo"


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
        (2, "up 50.00 pp", "up 50.00 pp from the four weeks before", "3: compares with the wrong period"),
        (2, "in 60.00% of reviews, up 50.00 pp", "rising from 10.00% to 60.00%, up 50.00 pp", None),
        (2, "in 60.00% of reviews, up 50.00 pp", "in 60.00% of reviews", "3: left out 50.00"),
        (2, "in 60.00% of reviews, up 50.00 pp", "rising from 12.00% to 60.00%", "3: unknown number 12.00"),
        (0, "Worse", "Better", "1: says the opposite"),
        (0, "80.00%", "80.00", "1: no unit after 80.00"),
        (0, "80.00% of reviews were negative", "80.00% of reviews were negative in week 50", None),
        (0, "80.00% of reviews were negative", "80.00% of reviews were negative in week 49", "1: puts 80.00 in the wrong period"),
        (0, "50.00% in week 49", "50.00% in week 50", "1: puts 50.00 in the wrong period"),
        (0, "80.00% of reviews were negative, up", "80.00% of reviews were negative compared with 50.00% in week 49, up", None),
        (0, "from 50.00% in week 49", "from week 49", "1: left out 50.00"),
        (0, "Worse: ", "", "1: doesn't start with Worse:"),
        (2, "in 60.00% of reviews, up", "in 60.00% of reviews in week 49, up", "3: puts 60.00 in the wrong period"),
        (2, "in 60.00% of reviews, up 50.00 pp", "rising from 10.00% in week 50 to 60.00%", "3: puts 10.00 in the wrong period"),
        (0, "negative, up", "negative today, up", "1: says today"),
    ],
)
def test_wrong_texts_are_rejected(line, old, new, reason):
    assert old in GOOD[line]
    text = [t.replace(old, new) if i == line else t for i, t in enumerate(GOOD)]
    assert summaries.problem("\n".join(text), DETAILS, JOB) == reason


def test_quotes_are_real_short_and_clean():
    assert summaries.problem("\n".join(GOOD), DETAILS.replace("macet", "lancar"), JOB) == "4: quotes a review that isn't there"
    assert summaries.problem("\n".join(GOOD), "[]", JOB) == "4: nothing about playback"
    assert summaries._quotable("nonton bola macet terus padahal wifi kencang")
    for text in ("macet terus", "aplikasi tolol macet terus tiap hari", "tolong hubungi saya di 081234567890 ya", "cek email saya budi@mail.com ya min", "saya merasa tertipu sudah bayar mahal"):
        assert not summaries._quotable(text)


def share(rate, with_change):
    return f"{rate.now:.2f}%" + (f" {summaries.moved(rate)}" if with_change else "")


def test_exact_problems_add_up_to_their_topic():
    parts = C.details["playback"]  # without the 2 that fit none of them
    assert [(p.name, p.count) for p in parts] == [("buffering", 18), ("black", 7)]
    assert sum(p.count for p in parts) + 2 == next(t.count for t in C.topics if t.name == "playback")
    assert C.details["login"] == ()


def test_ties_are_not_called_most_often():
    def point(*counts):
        parts = tuple(metrics.Rate("x", n, n * 2.0, None, False) for n in counts)
        return summaries.Point("Ads", metrics.Rate("ads", 10, 20.0, None, False), parts, ("a", "b", "c")[: len(counts)])

    assert summaries.exactly(point(6, 2), share) == "mostly a (12.00%); also b (4.00%)"
    assert summaries.exactly(point(4, 3, 3), share) == "most often a (8.00%); also b (6.00%) and c (6.00%)"
    assert summaries.exactly(point(4, 4), share) == "a (8.00%) and b (8.00%)"
    assert summaries.exactly(point(3, 3, 1), share) == "a (6.00%); b (6.00%); and c (2.00%)"
    assert summaries.exactly(point(3, 3), share, 1) == "a (6.00%)"
    assert summaries.exactly(point(), share) == ""


def test_every_topic_has_exact_problems():
    assert {t for t, _ in metrics.DETAIL_LABELS} == set(metrics.TOPICS)


def test_the_page_falls_back_when_the_numbers_changed(tmp_path):
    row = {"grain": "Weekly", "start": "2026-12-07", "facts": summaries.fingerprint(FOUND), "words": "[]", "text": "\n".join(GOOD), "details": DETAILS, "writer": summaries.WRITER}
    store.save_summaries(pd.DataFrame([row]), tmp_path)
    done = store.load_summaries(tmp_path)
    shown = summaries.show(done, frame(), PERIODS, NOW)
    assert shown.by_ai and [a for _, a in shown.answers] == GOOD
    # Its numbers come from the data, and all complaints are there.
    (main,), (ads,) = shown.points, shown.rest
    assert (main.label, round(main.rate.now, 2), main.quote) == ("Buffering & playback", 60.0, REVIEWS[0])
    assert summaries.exactly(main, share) == "mostly buffering, freezing or lag (40.00% up 40.00 pp); also a black screen or missing sound (15.56%)"
    assert summaries.exactly(ads, share, 1) == "too many ads" and ads.quote is None
    assert not summaries.show(done, frame().iloc[1:-1], PERIODS, NOW).by_ai


def plain(job):
    return "\n".join(" ".join(f.sentence for f in part) for part in job.answers[:3])


def no_details(job):
    return json.dumps([{"topic": c.topic, "quote": next(iter(c.quotes), None)} for c in job.complaints])


def test_every_period_with_other_numbers_is_written_again_newest_first(tmp_path):
    df = frame()
    told = store.load_stories(tmp_path)
    jobs = summaries.pending(df, store.load_summaries(tmp_path), told, date(2026, 12, 13))
    ends = [job.period.end for job in jobs]
    assert ends == sorted(ends, reverse=True)
    done = pd.DataFrame(
        [{"grain": j.period.grain, "start": pd.Timestamp(j.period.start), "facts": summaries.fingerprint(j.answers), "words": "[]", "text": plain(j), "details": no_details(j), "writer": summaries.WRITER} for j in jobs]
    )
    assert summaries.pending(df, done, told, date(2026, 12, 13)) == []
    wrong = done.assign(text=[t.replace("negative", "positive") if i == 0 else t for i, t in enumerate(done["text"])])
    assert [j.period for j in summaries.pending(df, wrong, told, date(2026, 12, 13))] == [jobs[0].period]  # a new check finds old mistakes
    edited = df.assign(day=df["day"].where(df["review_id"] != "0", pd.Timestamp("2026-12-02")))
    again = {(j.period.grain, j.period.start) for j in summaries.pending(edited, done, told, date(2026, 12, 13))}
    assert ("Daily", date(2026, 12, 1)) in again and ("Yearly", date(2026, 1, 1)) not in again


def small_change():
    c = metrics.overall(metrics.Comparison(**(C.__dict__ | {"negative": metrics.Rate("negative", 27, 80.0, 70.0, False)})))
    return summaries.Job(NOW, BEFORE, ((c,), *FOUND[1:]))


@pytest.mark.parametrize(
    "line,reason",
    [
        ("No clear change: negative reviews were up 10.00 pp from 70.00% to 80.00%.", None),
        ("No clear change: negative reviews rose sharply, up 10.00 pp from 70.00% to 80.00%.", "1: says sharply about a change that could be chance"),
        ("Negative reviews were up 10.00 pp from 70.00% to 80.00%.", "1: doesn't start with No clear change:"),
    ],
)
def test_a_change_that_could_be_chance_is_not_called_big(line, reason):
    assert summaries.problem("\n".join([line, *GOOD[1:]]), "[]", small_change()) == reason


def test_a_share_of_an_unfinished_month_is_not_put_in_the_month_before():
    month = Period("Monthly", date(2026, 12, 1), date(2026, 12, 21), date(2026, 12, 31))
    before = Period("Monthly", date(2026, 11, 1), date(2026, 11, 21), date(2026, 11, 30))
    job = summaries.Job(month, before, FOUND)
    for text, wrong in (
        ("Up 30.00 pp to 80.00% of reviews in the same days of Nov 2026.", "80.00"),
        ("Up 30.00 pp to 80.00% of reviews in November.", "80.00"),
        ("Up 30.00 pp to 80.00% of reviews, from 50.00% in the same days of Nov 2026.", None),
        ("Up from 50.00% in November 2026 to 80.00% in Dec 2026.", None),
        ("Up from 50.00% in December to 80.00%.", "50.00"),
    ):
        assert summaries._wrong_period(text, FOUND[0], job) == wrong


def test_a_sentence_without_a_verb_is_joined_to_the_one_before():
    assert summaries._tidy("Fewer people complained about Ads. 6.57% of reviews, down 6.25 pp.") == "Fewer people complained about Ads: 6.57% of reviews, down 6.25 pp."
    assert summaries._tidy("No clear trend. 6.57% of reviews were negative.") == "No clear trend. 6.57% of reviews were negative."


def test_the_first_period_is_not_compared():
    first = summaries.Job(NOW, None, ((metrics.Fact("80.00% of 45 reviews were negative.", (metrics.Number("80.00", "negative"),)),), *FOUND[1:]))
    assert summaries.reason_against(0, "80.00% of all reviews were negative.", first) is None
    assert summaries.reason_against(0, "It was worse than usual: 80.00% of reviews were negative.", first) == "compares with nothing"


def test_dates_of_the_period_are_not_unknown_numbers():
    for day in ("7 December 2026", "13 Dec", "December 7, 2026"):
        assert summaries.reason_against(0, GOOD[0][:-1] + f" to {day}.", JOB) is None
    assert summaries.reason_against(0, GOOD[0].replace("week 49", "14 December"), JOB) == "unknown number 14"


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


class Model:
    """Answers with the given texts in turn, and always quotes review B."""

    def __init__(self, *texts):
        self.texts, self.prompts = list(texts), []

    def complete(self, body):
        if body["n_predict"] == 1:
            return {"completion_probabilities": [{"top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in (("A", 0.1), ("B", 0.9))]}]}
        self.prompts.append(body["prompt"])
        return {"content": self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]}


def numbered(*lines):
    return "\n".join(f"{i}: {t}" for i, t in enumerate(lines, 1))


def test_only_the_rejected_line_is_written_again():
    wrong = GOOD[0].replace("80.00", "81.00")
    model = Model(numbered(wrong, *GOOD[1:]), GOOD[0])
    text, details, failed = summaries.write(model, JOB)
    assert text == "\n".join(GOOD) and len(failed) == 1
    assert "unknown number 81.00" in model.prompts[1] and "use only the numbers of the fact" in model.prompts[1]
    assert GOOD[2] not in model.prompts[1]
    assert json.loads(details) == [{"topic": "playback", "quote": REVIEWS[1]}]


def test_what_never_passes_becomes_the_plain_fact_and_a_real_review():
    text, details, failed = summaries.write(Model("1: 99.00% of reviews were negative."), JOB)
    assert text == plain(JOB) and summaries.problem(text, details, JOB) is None
    assert json.loads(details) == [{"topic": "playback", "quote": REVIEWS[1]}]
    assert len(failed) > 3 * summaries.TRIES


@pytest.mark.parametrize(
    "line,reason",
    [
        ("Yes, negative reviews are rising, up 9.00 pp: 60.00% over the last four weeks, from 51.00% in the four before.", None),
        ("Negative reviews are rising: up 9.00 pp from 51.00% in the four weeks before to 60.00%.", None),
        ("Negative reviews are rising from 51.00% over the last four weeks to 60.00% over the last four weeks, up 9.00 pp.", "mixes up 51.00"),
        ("Negative reviews are rising, up 9.00 pp to 60.00% over the last four weeks.", "left out 51.00"),
    ],
)
def test_a_trend_says_which_share_came_before(line, reason):
    trend = metrics.trend_fact(metrics.Rate("trend", 4, 60.0, 51.0, True), "Weekly")
    assert summaries.reason_against(1, line, summaries.Job(NOW, BEFORE, (FOUND[0], (trend,), *FOUND[2:]))) == reason


def test_a_sentence_that_starts_with_a_date_is_checked_on_its_own():
    number = (metrics.Fact("", (metrics.Number("60.00", "topic", topic="Ads"), metrics.Number("70", "day"), metrics.Number("8", "other"))),)
    line = "The biggest complaint was Ads, in 60.00% of reviews. 8 Dec stood out, with 70 negative reviews."
    job = summaries.Job(Period("Daily", date(2026, 12, 8), date(2026, 12, 8), date(2026, 12, 8)), None, FOUND)
    assert summaries.line_problem(summaries._without_dates(line, job), number, "") is None
