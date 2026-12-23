"""The summary at the top of the dashboard, written by Sahabat-AI for every period.

It answers the page's four questions, one line each. The numbers come from
`metrics`, so the model only has to copy them. Every line is checked: it may only
use the numbers of its own question, with the right direction and topic beside
them, and only names from what the model was given. If the data changes later, or
no text passes, the page shows the plain facts instead.
"""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

import pandas as pd

from vidio_reviews import metrics, stories
from vidio_reviews.label import MODEL, Labeler
from vidio_reviews.metrics import Fact, Number
from vidio_reviews.periods import Period, all_periods, compared_with

QUESTIONS = ("Is it better or worse?", "Is it a trend?", "What is behind it?", "What are people saying?")
TRIES = 6
SLOTS = 2
GRAINS = ("Yearly", "Quarterly", "Monthly", "Weekly", "Daily")

PROMPT = """You are a senior data analyst at Vidio, an Indonesian streaming app. You write the summary at the top of a \
dashboard about its Google Play reviews, for a busy product manager. This one covers {period}{compare}.

Facts for each question (all correct):
1. Is it better or worse? {better}
2. Is it a trend? {trend}
3. What is behind it? {behind}
4. What are people saying? {voices}

Answer the four questions in plain English, on exactly four lines that start with "1:", "2:", "3:" and "4:".
- One or two short sentences per line, at most 50 words. Start with the answer itself.
- For 1, 2 and 3, use only the facts of that question. Copy numbers exactly, with all decimals and units. "pp" means \
percentage points. Never calculate, round or add a number.
- If the facts say a change is within the normal ups and downs, line 1 must say so too, and must not call it big or \
significant.
- The last few periods and the ones before them are only for 2. In 1 and 3, compare with the period named in 1.
- If there is no earlier period in the facts, don't compare. Never write "today" or "yesterday".
- A number of negative reviews on one day is about all complaints together, not about one topic.
- For 4, say in your own words what went wrong for reviewers. Name a match, show or event if they do. No numbers, and \
don't repeat the topic names from 3.
- These are complaints, not proven facts, so write "reviewers said" or "people complained".
- Don't guess causes, don't give advice, and don't use quotes or formatting."""
WRITER = "sahabat-ai-9b-" + hashlib.sha256((MODEL[1] + PROMPT).encode()).hexdigest()[:8]

UP = r"\b(up|more|rose|rise|risen|rising|increas\w*|higher|grew|grown|growth|gained?|climb\w*|jump\w*|worse\w*)\b"
DOWN = r"\b(down|fewer|less|fell|fall\w*|drop\w*|decreas\w*|declin\w*|lower\w*|shrank|better|improv\w*)\b"
FEW = r"\b(two|three|four) (days|weeks|months|quarters|years)\b"
# What the model is told about a rejected line, when the reason alone doesn't explain it.
HINTS = {
    "compares with nothing": "there is no earlier period, so only say how many reviews were negative, without words like more, higher or usual",
    "leaves out that it could be chance": "add that the change is within the normal ups and downs",
    "says the opposite": "copy up or down from the facts; down means better, up means worse",
    "repeats itself": "say each thing once",
    "crude word": "leave that out",
    "unknown number": "use only numbers from the facts of that question, and never calculate one",
    "in the wrong period": "the share now belongs to the period this summary covers, and only the share after 'from' to the one before",
    "wrong words around": "write each number right after its own topic, with the right direction, up or down, just before the change",
}
SERIES = {"liga 1", "formula 1"}  # reviewers often write these without the number
CRUDE = r"\b(porn\w*|yahudi|jews?|jewish|kafir|sex\w*|bitch|fuck\w*|shit\w*)\b"
STRONG = r"\b(significant\w*|sharp\w*|large|big|huge|much|dramatic\w*|strong\w*|substantial\w*|considerabl\w*|major)\b"
LABELS = sorted(metrics.TOPIC_LABELS.values(), key=len, reverse=True)
TOPIC_WORDS = "|".join(re.escape(part) for label in LABELS if label != "Other" for part in label.split(" & "))
KNOWN = stories.KNOWN | {w.casefold() for label in LABELS for w in re.findall(r"\w+", label)} | {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "japanese", "korean", "american", "america", "pay",
    "reviewers", "people", "sahabat-ai", "yes", "no", "wi-fi", "internet",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec", "january", "february", "march",
    "april", "june", "july", "august", "september", "october", "november", "december", "q1", "q2", "q3", "q4",
}  # fmt: skip


@dataclass(frozen=True)
class Job:
    period: Period
    before: Period | None
    answers: tuple[tuple[Fact, ...], ...]  # the facts of questions 1, 2 and 3
    voices: tuple[str, ...]  # what question 4 is based on
    words: str = "[]"


def answers(df: pd.DataFrame, periods: list[Period], period: Period) -> tuple[tuple[Fact, ...], ...] | None:
    compared = metrics.compare(df, period, compared_with(periods, period))
    if compared is None:
        return None
    trend = metrics.trend_fact(metrics.direction(df, periods, period), period.grain)
    return (metrics.overall(compared),), (trend,), tuple(metrics.facts(compared))


def fingerprint(found: tuple[tuple[Fact, ...], ...]) -> str:
    return hashlib.md5("\n".join(f.sentence for part in found for f in part).encode()).hexdigest()[:12]


def _nearest(pattern: str, sentence: str, at: int) -> str | None:
    """The match closest to a position; words just before a number win over words after it."""
    found = [(at - m.end() if m.end() <= at else (m.start() - at) * 1.2, m.group()) for m in re.finditer(pattern, sentence, re.I)]
    return min(found)[1] if found else None


def _fits(number: Number, sentence: str, start: int, end: int, before: str = "") -> bool:
    """Do the words around a number say what it is? `before` is the text in front of the sentence."""
    around = sentence[max(0, start - 70) : end + 70].casefold()
    about = _nearest("negative|positive", sentence, start) or _nearest("negative|positive", before, len(before))
    if number.kind in ("negative", "day") and (about or "").casefold() != "negative":
        return False
    if number.kind == "day" and re.search(rf"{TOPIC_WORDS}|issue|problem|mention|\babout\b|complain", sentence, re.I):
        return False  # a day's negative reviews are about everything, not one topic
    if number.topic:
        # "Ads (17.27% of reviews, up 5.73 pp) and Content (...)": a number belongs to the topic before it.
        found = list(re.finditer("|".join(map(re.escape, LABELS)), sentence, re.I))
        earlier = [m for m in found if m.end() <= start]
        near = earlier[-1] if earlier else found[0] if found else None
        if near and near.group().casefold() != number.topic.casefold():
            return False
    if number.up is not None:
        direction = _nearest(f"{UP}|{DOWN}", around, min(70, start))
        if direction is None or bool(re.fullmatch(UP, direction, re.I)) != number.up:
            return False
    return True


def _without_dates(line: str, job: Job) -> str:
    """Hides the dates of the period and the one before, so only real numbers are left to check."""
    dates = set()
    for period in filter(None, (job.period, job.before)):
        for d in (period.start, period.end):
            for day in (f"{d.day} {d:%B}", f"{d.day} {d:%b}", f"{d:%B} {d.day}", f"{d:%b} {d.day}"):
                dates |= {day, f"{day} {d.year}", f"{day}, {d.year}"}
            dates.add(str(d.year))
    pattern = "|".join(re.escape(d) for d in sorted(dates, key=len, reverse=True))
    return re.sub(rf"(?<![\w.,])(?:{pattern})(?![\w%]|[.,]\d| pp)", lambda m: "§" * len(m.group()), line)


def line_problem(line: str, facts: tuple[Fact, ...], given: str) -> str | None:
    if not 15 <= len(line) <= 500:
        return f"length {len(line)}"
    if not line.endswith((".", "!")):
        return "not finished"
    if re.search(r"[*#•\"“”]", line):
        return "has formatting"
    numbers = [n for f in facts for n in f.numbers]
    at = 0
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9§])", line):
        at = line.index(sentence, at)
        for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", sentence):
            value = m.group().rstrip(",")
            matches = [n for n in numbers if n.text == value]
            if not matches:
                named = re.search(r"([A-Za-z]+)[ -]$", sentence[: m.start()])
                if named and (name := f"{named.group(1)} {value}".casefold()) and (name in given or name in SERIES):
                    continue  # part of a name or date, such as Byon Combat 3 or week 49
                return f"unknown number {value}"
            if not any(_fits(n, sentence, m.start(), m.end(), line[:at]) for n in matches):
                return f"wrong words around {value}"
            if all(n.unit for n in matches) and not any(sentence[m.end() :].startswith(n.unit) for n in matches):
                return f"no unit after {value}"
        for word in re.findall(r"[^\W\d_][\w'’-]*", sentence)[1:]:
            plain = re.sub(r"['’]s$", "", word).casefold()
            if word[0].isupper() and plain not in KNOWN and plain not in given and stories.SAME.get(plain, plain) not in given:
                return f"unknown name {word}"
    return None


def _names(period: Period) -> str:
    """A pattern for the ways a text can name a period: '20 Dec 2026', 'December 20', 'week 51', 'Nov', 'Q3 2026'."""
    d = period.start
    names = {period.name}
    if period.grain == "Daily":
        for day in (f"{d.day} {d:%b}", f"{d.day} {d:%B}", f"{d:%b} {d.day}", f"{d:%B} {d.day}"):
            names |= {day, f"{day} {d.year}", f"{day}, {d.year}"}
    elif period.grain == "Monthly":
        names |= {f"{d:%b}", f"{d:%B}", f"{d:%B} {d.year}"}
    elif period.grain == "Quarterly":
        names.add(period.name.split()[0])
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))


def _wrong_period(line: str, facts: tuple[Fact, ...], job: Job) -> str | None:
    """A share said to be from the other period, as in '68.03% of reviews in Nov' when that is December's."""
    if job.before is None:
        return None
    numbers = [n for f in facts for n in f.numbers if n.unit == "%"]
    for m in re.finditer(r"(?<![\w.])(\d+\.\d+)%", line):
        past = {n.past for n in numbers if n.text == m.group(1)}
        if len(past) != 1:  # both periods have this number, so either name is right
            continue
        other = job.period if past.pop() else job.before
        # Only words like "of reviews were negative" may come between; "from" or "than" starts another number.
        between = r"(?:(?!\b(?:from|than|compared|versus|vs|to|in|on)\b)[^\d%.,;])*?"
        if re.match(rf"{between}\b(?:in|on|for|during) (?:the same days of )?(?:{_names(other)})(?!\w)", line[m.end() :], re.I):
            return m.group(1)
    return None


def _opposite(line: str, up: bool | None) -> bool:
    """Does a line about a rise use a word for a fall, or the other way around?"""
    return up is not None and re.search(DOWN if up else UP, line, re.I) is not None


def _repeats(line: str, words: int = 7) -> bool:
    said = re.findall(r"[\w'’-]+", line.casefold())
    parts = [tuple(said[i : i + words]) for i in range(len(said) - words + 1)]
    return len(parts) != len(set(parts))


def split(text: str) -> list[str]:
    """The four lines, without their numbers. Empty if the model didn't write exactly four."""
    lines = [re.match(r"\s*([1-4])\s*[:.)]\s*(.+)", row) for row in text.strip().splitlines() if row.strip()]
    if len(lines) != 4 or not all(lines) or [m.group(1) for m in lines] != ["1", "2", "3", "4"]:
        return []
    return [re.sub(r" percentage points?\b", " pp", " ".join(re.sub(r"[\"“”]", "", m.group(2)).split())) for m in lines]


def problem(lines: list[str], job: Job) -> str | None:
    """Why a text can't be used, or None if it's fine."""
    if not lines:
        return "not four lines"
    names = [job.period.label, job.period.title, job.before.compared_name if job.before else ""]
    for at, line in enumerate(lines):
        facts = job.answers[at] if at < 3 else ()
        given = " ".join([*names, *(f.sentence for f in facts), *(job.voices if at == 3 else ())]).casefold()
        if reason := line_problem(_without_dates(line, job), facts, given):
            return f"{at + 1}: {reason}"
        if share := _wrong_period(line, facts, job):
            return f"{at + 1}: puts {share} in the wrong period"
        if word := re.search(r"\b(today|yesterday|tonight|tomorrow)\b", line, re.I):
            return f"{at + 1}: says {word.group()}"
    first = job.answers[0][0]
    share = first.numbers[0].text
    if share not in lines[0]:
        return f"1: left out {share}"
    if job.before is None and re.search(rf"{UP}|{DOWN}|\b(usual|average|normal|than)\b", lines[0], re.I):
        return "1: compares with nothing"
    if re.search(FEW, lines[0], re.I) or re.search(FEW, lines[2], re.I):
        return "3: compares with the wrong period" if re.search(FEW, lines[2], re.I) else "1: compares with the wrong period"
    if "normal ups and downs" in first.sentence:
        if word := re.search(STRONG, lines[0], re.I):
            return f"1: says {word.group()} about a change that could be chance"
        if not re.search(r"normal|no clear|not a clear|chance", lines[0], re.I):
            return "1: leaves out that it could be chance"
    for at in (0, 1):
        if _opposite(lines[at], next((n.up for f in job.answers[at] for n in f.numbers if n.up is not None), None)):
            return f"{at + 1}: says the opposite"
    if _repeats(lines[3]):
        return "4: repeats itself"
    if word := re.search(CRUDE, lines[3], re.I):
        return f"4: crude word {word.group()}"
    if any(f.sentence.startswith("No single complaint") for f in job.answers[2]) and re.search(r"\b(more|fewer) people\b", lines[2], re.I):
        return "3: says a complaint changed"
    if re.search(r"\w & \w", lines[3]):
        return "4: repeats a topic name"
    trend = job.answers[1][0].sentence
    if trend.startswith("No,") and not re.search(r"steady|stable|\bno\b|\bnot\b|similar|same|unchanged", lines[1], re.I):
        return "2: says there is a trend"
    if trend.startswith("Yes,") and re.search(r"steady|stable|\bno\b|\bnot\b|unchanged", lines[1], re.I):
        return "2: says there is no trend"
    return None


def make_job(df: pd.DataFrame, told: pd.DataFrame, periods: list[Period], period: Period) -> Job | None:
    found = answers(df, periods, period)
    if found is None:
        return None
    voices, words = [], "[]"
    if period.grain in ("Daily", "Weekly"):
        story = told[(told["grain"] == period.grain) & (told["start"] == pd.Timestamp(period.start))]
        if len(story):
            voices, words = [f"What stood out: {story.iloc[0]['text']}"], story.iloc[0]["words"]
    else:
        weeks = told[(told["grain"] == "Weekly") & (told["start"] >= pd.Timestamp(period.start))]
        weeks = weeks[weeks["start"] + pd.Timedelta(days=6) <= pd.Timestamp(period.end)].nlargest(3, "mentions").sort_values("start")
        voices = [f"What stood out in the week of {s.day} {s:%b}: {t}" for s, t in zip(weeks["start"], weeks["text"])]
    # Typical reviews about the complaints that clearly grew, or else the biggest ones.
    before = compared_with(periods, period)
    compared = metrics.compare(df, period, before)
    grew = [t.name for t in compared.movers() if t.change > 0]
    topics = [*grew, *(t.name for t in compared.topics if t.name not in ("other", *grew) and t.count)][:2]
    bad = metrics.negative(metrics.within(df, period))
    for topic in topics:
        about = bad[(bad["topic"] == topic) & (bad["content"].str.split().str.len() >= 4)]
        order = about["review_id"].map(lambda i: hashlib.md5(i.encode()).hexdigest()).sort_values().index
        texts = [" ".join(t.split())[:180] for t in about.loc[order, "content"].head(5)]
        voices += [f"A review: {t}" for t in texts]
    return Job(period, before, found, tuple(voices), words)


def pending(df: pd.DataFrame, done: pd.DataFrame, told: pd.DataFrame, end: date) -> list[Job]:
    """Periods whose summary is missing, or was written for other numbers, newest first.

    People can edit a review from years ago, so this looks at every period, not only recent ones.
    """
    have = done[done["writer"] == WRITER]
    have = set(zip(have["grain"], have["start"].dt.date, have["facts"]))
    jobs = []
    for grain in GRAINS:
        periods = all_periods(grain, end)
        for period in periods:
            job = make_job(df, told, periods, period)
            if job and (grain, period.start, fingerprint(job.answers)) not in have:
                jobs.append(job)
    return sorted(jobs, key=lambda job: job.period.end, reverse=True)


def write(model: Labeler, job: Job, slot: int = 0) -> tuple[str | None, list[str]]:
    better, trend, behind = (" ".join(f.sentence for f in part) for part in job.answers)
    voices = "\n" + "\n".join(f"- {v}" for v in job.voices) if job.voices else "Nobody described a problem in this period."
    compare = f", compared with {job.before.compared_name}" if job.before else ""
    prompt = PROMPT.format(period=job.period.label, compare=compare, better=better, trend=trend, behind=behind, voices=voices)
    failed, again = [], ""
    for attempt in range(TRIES):
        answer = model.complete(
            {
                "prompt": f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n{again}",
                "n_predict": 380,
                "temperature": 0.2 * attempt,
                "seed": attempt,
                "cache_prompt": True,
                "id_slot": slot,
            }
        )
        lines = split(answer["content"])
        reason = problem(lines, job)
        if reason is None:
            return "\n".join(lines), failed
        failed.append(f"{reason} | {answer['content'].strip()}")
        hint = next((f" ({h})" for start, h in HINTS.items() if start in reason), "")
        again = (
            f"{answer['content'].strip()}<end_of_turn>\n<start_of_turn>user\nThat can't be used. Problem in line {reason}{hint}. "
            "Fix it using only the facts, and write all four lines again.<end_of_turn>\n<start_of_turn>model\n"
        )
    return None, failed


def write_all(model: Labeler, jobs: list[Job]) -> pd.DataFrame:
    def work(slot: int) -> list[dict]:
        rows = []
        for job in jobs[slot::SLOTS]:
            text, failed = write(model, job, slot)
            rows.append(
                {
                    "grain": job.period.grain, "start": job.period.start.isoformat(), "facts": fingerprint(job.answers),
                    "words": job.words, "text": text, "writer": WRITER, "failed": json.dumps(failed, ensure_ascii=False),
                }
            )  # fmt: skip
        return rows

    with ThreadPoolExecutor(SLOTS) as pool:
        return pd.DataFrame([row for part in pool.map(work, range(SLOTS)) for row in part])


@dataclass(frozen=True)
class Shown:
    answers: tuple[tuple[str, str], ...]  # question and answer
    by_ai: bool
    words: list[list]


def show(done: pd.DataFrame, df: pd.DataFrame, periods: list[Period], period: Period) -> Shown:
    """What the page displays for a period."""
    found = answers(df, periods, period)
    if found is None:
        return Shown((), False, [])
    row = done[(done["grain"] == period.grain) & (done["start"] == pd.Timestamp(period.start)) & (done["facts"] == fingerprint(found))]
    if len(row) and isinstance(row.iloc[0]["text"], str):
        return Shown(tuple(zip(QUESTIONS, row.iloc[0]["text"].split("\n"))), True, json.loads(row.iloc[0]["words"]))
    return Shown(tuple((q, " ".join(f.sentence for f in part)) for q, part in zip(QUESTIONS, found)), False, [])


def save(new: pd.DataFrame) -> int:
    from vidio_reviews import store

    if set(new["writer"]) != {WRITER}:
        raise ValueError("these summaries were made with a different model or prompt")
    return store.save_summaries(new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--import", dest="file", required=True, help="CSV made by the notebook")
    print(save(pd.read_csv(parser.parse_args().file)), "summaries")


if __name__ == "__main__":
    main()
