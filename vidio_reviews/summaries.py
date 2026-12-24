"""The summary at the top of the dashboard, for every period.

It answers the page's four questions. For the first three, Sahabat-AI rewrites facts that
`metrics` worked out. For the last, it has already labeled what exactly is wrong in each
negative review, so what people complain about is counted, not described from memory. It then
picks a real review to quote. Each line is checked on its own: it may only use the numbers of
its own question, with the right direction, period and topic beside them, and nothing important
may be missing. What fails is written again, and if it keeps failing, the page gets the plain fact.
"""

import argparse
import hashlib
import json
import math
import re
import string
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

import pandas as pd

from vidio_reviews import metrics, stories
from vidio_reviews.label import MODEL, Labeler
from vidio_reviews.metrics import Fact, Number
from vidio_reviews.periods import FIRST_LABELED_DAY, Period, all_periods, compared_with

QUESTIONS = ("Is it better or worse?", "Is it a trend?", "What is behind it?", "What are people saying?")
TRIES = 6
SLOTS = 4
GRAINS = ("Yearly", "Quarterly", "Monthly", "Weekly", "Daily")
MAX_DETAILED = 5  # complaints that get their own point; the rest are listed with their shares
MIN_SHARE, ALWAYS = 3.0, 3  # percent of reviews a complaint needs for that, except the biggest ones
MAX_PARTS = 3  # exact problems named per complaint
MAX_QUOTES = 12  # reviews the model can choose a quote from

PROMPT = """You are a senior data analyst at Vidio, an Indonesian streaming app. You write the summary at the top of a \
dashboard about its Google Play Store reviews, for a busy product manager. This one covers {period}{compare}.

Facts (all correct):
1. Is it better or worse? {better}
2. Is it a trend? {trend}
3. What is behind it? {behind}

Rewrite each fact in plain English, on exactly three lines that start with "1:", "2:" and "3:".
- Leave nothing out. Keep every number, unit, topic name, date and direction exactly as given, with all decimals. "pp" \
means percentage points. Never calculate, round or add a number.
- If fact 1 starts with "Better:", "Worse:" or "No clear change:", start line 1 with the same words.
- In line 2, say which number is for the last few periods and which is for the ones before them.
- A number of negative reviews on one day is about all complaints together, not about one topic.
- At most two sentences and 60 words per line. No causes, advice, quotes or formatting. Never write "today" or "yesterday"."""

ONE_LINE = """This fact is from a dashboard about reviews of the streaming app Vidio:
{fact}

Say it in plain English, in one or two short sentences. Leave nothing out, and keep every number, unit, name, date and \
direction exactly as given. Never calculate or add a number. Answer only with the sentences."""

CHOOSE = """Below are Google Play Store reviews of Vidio, an Indonesian streaming app. All of them complain about {claim}.

{reviews}

One of them will be shown to the CEO of Vidio. Which one describes that problem most clearly and concretely, in a polite way?
Answer with one letter."""
WRITER = "sahabat-ai-9b-" + hashlib.sha256("".join((MODEL[1], PROMPT, ONE_LINE, CHOOSE)).encode()).hexdigest()[:8]

UP = r"\b(up|more|rose|rise|risen|rising|increas\w*|higher|grew|grown|growth|gained?|climb\w*|jump\w*|worse\w*)\b"
DOWN = r"\b(down|fewer|less|fell|fall\w*|drop\w*|decreas\w*|declin\w*|lower\w*|shrank|better|improv\w*)\b"
FEW = r"\b(two|three|four) (days|weeks|months|quarters|years)\b"
# What the model is told about a rejected line, when the reason alone doesn't explain it.
HINTS = {
    "compares with nothing": "there is no earlier period, so only say how many reviews were negative, without words like more, higher or usual",
    "says the opposite": "copy up or down from the fact; down means better, up means worse",
    "length": "write one or two short sentences",
    "unknown number": "use only the numbers of the fact, and never calculate one",
    "calls it steady": "say that there is no clear trend and that the difference could be chance",
    "unknown name": "leave that name out",
    "in the wrong period": "the share now belongs to the period this summary covers, and only the share after 'from' to the one before",
    "wrong words around": "write each number right after its own topic, with the right direction, up or down, just before the change",
    "mixes up": "say that this number is for the periods before",
}
SERIES = {"liga 1", "formula 1"}  # reviewers often write these without the number
RUDE = (
    r"\b(anj|a?njir|n?jir|bjir|ajg|bangsat|bgst|bgsd|bngs|bangke|kont|kntl|memek|mmk|pepek|jembut|ngent|jancok|jancuk|dancok|cuk\b|cok\b|"
    r"tolol|goblo|goblg|gblk|bego|bodo|dongo|dungu|idiot|babi|monyet|\w*nyet\b|tai+k?\b|tae+k|pea\b|asu\b|asw\b|setan|iblis|najis|kampret|geblek|"
    r"sialan|laknat|sundal|brengsek|mampus|bacot|e?ndasmu|sampah|busuk|bapuk|ampas|cacat|kocak|penipu|\w*tipu|nipu|maling|pencuri|rampok|korup|"
    r"scam|hoax|\w*bodoh\w*|boikot|hentai|porn|yahudi|kafir|pki\b|fuck|shit|njing)"
)
STRONG = r"\b(significant\w*|sharp\w*|large|big|huge|much|dramatic\w*|strong\w*|substantial\w*|considerabl\w*|major)\b"
LABELS = sorted(metrics.TOPIC_LABELS.values(), key=len, reverse=True)
TOPIC_WORDS = "|".join(re.escape(part) for label in LABELS if label != "Other" for part in label.split(" & "))
KNOWN = stories.KNOWN | {w.casefold() for label in LABELS for w in re.findall(r"\w+", label)} | {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "japanese", "korean", "american", "america", "indian", "chinese", "thai", "turkish", "western", "group", "pay",
    "reviewers", "people", "sahabat-ai", "yes", "no", "wi-fi", "internet",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec", "january", "february", "march",
    "april", "june", "july", "august", "september", "october", "november", "december", "q1", "q2", "q3", "q4",
}  # fmt: skip


@dataclass(frozen=True)
class Complaint:
    """One of the main complaints of a period and the reviews that can be quoted."""

    topic: str
    claim: str  # what most of them say, in a few words
    quotes: tuple[str, ...]  # whole reviews about that, short and clean enough to show


@dataclass(frozen=True)
class Job:
    period: Period
    before: Period | None
    answers: tuple[tuple[Fact, ...], ...]  # the facts of questions 1, 2 and 3, and each complaint's share
    complaints: tuple[Complaint, ...] = ()
    stories: tuple[tuple[str, str], ...] = ()  # when, and what stood out
    words: str = "[]"


def answers(df: pd.DataFrame, periods: list[Period], period: Period) -> tuple[tuple[Fact, ...], ...] | None:
    compared = metrics.compare(df, period, compared_with(periods, period))
    return None if compared is None else _answers(df, periods, period, compared)


def _answers(df: pd.DataFrame, periods: list[Period], period: Period, compared: metrics.Comparison) -> tuple[tuple[Fact, ...], ...]:
    trend = metrics.trend_fact(metrics.direction(df, periods, period), period.grain)
    shares = tuple(Fact(f"{t.name} {t.now:.2f} {t.before or 0:.2f}", ()) for t in compared.topics)
    return (metrics.overall(compared),), (trend,), tuple(metrics.facts(compared)), shares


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


def split(text: str, lines: int = 3) -> list[str]:
    """The numbered lines without their numbers, with None for a missing one."""
    found = {m[1]: m[2] for m in re.finditer(r"^\s*(\d)\s*[:.)]\s*(.+)$", text, re.M)}
    return [_tidy(found[str(i)]) if str(i) in found else None for i in range(1, lines + 1)]


def _tidy(line: str) -> str:
    line = re.sub(r"[\"“”*]", "", " ".join(line.split()))
    line = re.sub(r" percentage points?\b", " pp", re.sub(r"^\d\s*[:.)]\s+", "", line))
    # "Fewer people complained about Ads. 6.57% of reviews, down 6.25 pp." isn't a sentence.
    return re.sub(r"\. (\d+\.\d+% (?:over|of reviews,))", r": \1", line)


def _left_out(line: str, facts: tuple[Fact, ...], at: int) -> str | None:
    """Something a reader needs that the line doesn't say."""
    for n in (n for f in facts for n in f.numbers):
        if at == 2 and n.topic and n.topic.casefold() not in line.casefold():
            return n.topic
        needed = n.kind in ("negative", "day") or n.up is not None or (at == 2 and n.topic and not n.past)
        if needed and n.text not in line:
            return n.text
    return None


def _mixed_up(line: str, facts: tuple[Fact, ...]) -> str | None:
    """In a trend, the share of the earlier periods has to be called that."""
    shares = [n.text for f in facts for n in f.numbers if n.kind == "negative"]
    if len(shares) != 2 or shares[0] == shares[1]:
        return None
    at = line.index(shares[1])
    ahead = re.split(r"\d+\.\d+", line[:at])[-1]
    behind = re.split(r"\d+\.\d+", line[at + len(shares[1]) :])[0]
    return None if re.search(r"\b(before|earlier|previous|prior|preceding)\b", f"{ahead} {behind}", re.I) else shares[1]


def reason_against(at: int, line: str | None, job: Job) -> str | None:
    """Why a line can't be used, or None if it's fine. `at` is the question, from 0 to 2."""
    if not line:
        return "is missing"
    facts = job.answers[at]
    if line == " ".join(f.sentence for f in facts):
        return None  # the plain fact itself
    names = [job.period.label, job.period.title, job.before.compared_name if job.before else ""]
    given = " ".join([*names, *(f.sentence for f in facts)]).casefold()
    if reason := line_problem(_without_dates(line, job), facts, given):
        return reason
    if word := re.search(r"\b(today|yesterday|tonight|tomorrow)\b", line, re.I):
        return f"says {word.group()}"
    if share := _wrong_period(line, facts, job):
        return f"puts {share} in the wrong period"
    if _opposite(line, next((n.up for f in facts for n in f.numbers if n.up is not None), None)) and at < 2:
        return "says the opposite"
    if at == 0 and job.before is None and re.search(rf"{UP}|{DOWN}|\b(usual|average|normal|than)\b", line, re.I):
        return "compares with nothing"
    if missing := _left_out(line, facts, at):
        return f"left out {missing}"
    if at != 1 and re.search(FEW, line, re.I):
        return "compares with the wrong period"
    first = facts[0].sentence if facts else ""
    if at == 0:
        verdict = re.match(r"(Better|Worse|No clear change):", first)
        if verdict and not line.startswith(verdict.group()):
            return f"doesn't start with {verdict.group()}"
        if first.startswith("No clear change") and (word := re.search(STRONG, line, re.I)):
            return f"says {word.group()} about a change that could be chance"
    if at == 1:
        steady = r"steady|stable|chance|\bno\b|\bnot\b|similar|same|unchanged"
        if first.startswith("No") and not re.search(steady, line, re.I):
            return "says there is a trend"
        if first.startswith("No clear") and re.search(r"steady|stable|unchanged", line, re.I):
            return "calls it steady"
        if first.startswith("Yes,") and re.search(steady.replace("|similar|same", ""), line, re.I):
            return "says there is no trend"
        if share := _mixed_up(line, facts):
            return f"mixes up {share}"
    if at == 2 and any(f.sentence.startswith("No single complaint") for f in facts) and re.search(r"\b(more|fewer) people\b", line, re.I):
        return "says a complaint changed"
    return None


def problem(text: str, details: str, job: Job) -> str | None:
    """What is wrong with a saved summary, or None if it's fine."""
    lines = text.split("\n")
    if len(lines) != 3:
        return "not three lines"
    for at, line in enumerate(lines):
        if reason := reason_against(at, line, job):
            return f"{at + 1}: {reason}"
    saved = {d["topic"]: d for d in json.loads(details)}
    for complaint in job.complaints:
        d = saved.get(complaint.topic)
        if d is None:
            return f"4: nothing about {complaint.topic}"
        if d["quote"] not in (complaint.quotes or (None,)):
            return "4: quotes a review that isn't there"
    return None


def _quotable(text: str) -> bool:
    """Short, whole and clean, without anything that could be a phone number, address or link."""
    return 5 <= len(text.split()) <= 30 and len(text) <= 180 and not re.search(rf"\d{{5}}|@|https?:|www\.|{RUDE}", text, re.I)


def _complaints(compared: metrics.Comparison, bad: pd.DataFrame) -> tuple[Complaint, ...]:
    """The biggest complaints, and those that clearly grew, with a repeatable random choice of reviews to quote."""
    ranked = [t for t in compared.topics if t.name != "other" and t.count]
    grew = {t.name for t in compared.movers() if t.change > 0}
    big = [t.name for i, t in enumerate(ranked) if i < ALWAYS or t.now >= MIN_SHARE or t.name in grew]
    # Clear growers first, so they always fit.
    kept = set(sorted(big, key=lambda name: name not in grew)[:MAX_DETAILED])
    found = []
    for name in (t.name for t in ranked if t.name in kept):
        about, claim, quotes = bad[bad["topic"] == name], metrics.TOPIC_LABELS[name], ()
        for part in compared.details[name]:  # quote the biggest problem, or the next one if nobody put it well
            if quotes := _quotes(about[about["detail"] == part.name]):
                claim = metrics.DETAIL_LABELS[name, part.name]
                break
        found.append(Complaint(name, claim, quotes))
    return tuple(found)


def _quotes(about: pd.DataFrame) -> tuple[str, ...]:
    texts = {" ".join(t.split()): None for t in about.loc[_shuffled(about["review_id"]), "content"]}
    return tuple([t for t in texts if _quotable(t)][:MAX_QUOTES])


def _shuffled(ids: pd.Series) -> pd.Index:
    return ids.map(lambda i: hashlib.md5(i.encode()).hexdigest()).sort_values().index


def _stories(told: pd.DataFrame, period: Period) -> tuple[tuple[tuple[str, str], ...], str]:
    """What stood out: in the day or week itself, or in up to three weeks of a longer period."""
    if period.grain in ("Daily", "Weekly"):
        own = told[(told["grain"] == period.grain) & (told["start"] == pd.Timestamp(period.start))]
        return tuple(("", t) for t in own["text"]), own["words"].iloc[0] if len(own) else "[]"
    weeks = told[(told["grain"] == "Weekly") & (told["start"] >= pd.Timestamp(period.start))]
    weeks = weeks[weeks["start"] + pd.Timedelta(days=6) <= pd.Timestamp(period.end)].nlargest(3, "mentions").sort_values("start")
    return tuple((f"{s.day} {s:%b}", t) for s, t in zip(weeks["start"], weeks["text"])), "[]"


def make_job(df: pd.DataFrame, told: pd.DataFrame, periods: list[Period], period: Period) -> Job | None:
    before = compared_with(periods, period)
    compared = metrics.compare(df, period, before)
    if compared is None:
        return None
    stood_out, words = _stories(told, period)
    complaints = _complaints(compared, metrics.negative(metrics.within(df, period)))
    return Job(period, before, _answers(df, periods, period, compared), complaints, stood_out, words)


def pending(df: pd.DataFrame, done: pd.DataFrame, told: pd.DataFrame, end: date) -> list[Job]:
    """Periods whose summary is missing, was written for other numbers, or fails a check, newest first.

    People can edit a review from years ago, so this looks at every period, not only recent ones. Saved
    texts are checked again each time, so a new check also finds old mistakes.
    """
    have = done[(done["writer"] == WRITER) & done["text"].notna()]
    have = {(row.grain, row.start.date()): row for row in have.itertuples()}
    df = df[df["day"] >= pd.Timestamp(FIRST_LABELED_DAY)]  # no period starts earlier, and this is much faster
    jobs = []
    for grain in GRAINS:
        periods = all_periods(grain, end)
        for period in periods:
            job = make_job(df, told, periods, period)
            if job is None:
                continue
            row = have.get((grain, period.start))
            if row is None or row.facts != fingerprint(job.answers) or problem(row.text, row.details, job):
                jobs.append(job)
    return sorted(jobs, key=lambda job: job.period.end, reverse=True)


def _ask(model: Labeler, prompt: str, slot: int, attempt: int = 0, words: int = 200) -> str:
    body = {
        "prompt": f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n",
        "n_predict": words, "temperature": 0.2 * attempt, "seed": attempt, "cache_prompt": True, "id_slot": slot,
    }  # fmt: skip
    return model.complete(body)["content"].strip()


def _letters(model: Labeler, prompt: str, slot: int) -> dict[str, float]:
    """The chance of each letter as the answer."""
    body = {
        "prompt": f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n",
        "n_predict": 1, "temperature": 0, "n_probs": 30, "cache_prompt": True, "id_slot": slot,
    }  # fmt: skip
    top = model.complete(body)["completion_probabilities"][0]["top_logprobs"]
    return {t["token"]: math.exp(t["logprob"]) for t in top}


def _again(prompt: str, line: str | None, reason: str) -> str:
    hint = next((f" ({h})" for start, h in HINTS.items() if start in reason), "")
    return f"{prompt}\n\nAn earlier answer can't be used: {line}\nThe problem: {reason}{hint}."


def write(model: Labeler, job: Job, slot: int = 0) -> tuple[str, str, list[str]]:
    """Three lines, the stories and quotes as JSON, and everything rejected with its reason."""
    facts = [" ".join(f.sentence for f in part) for part in job.answers[:3]]
    compare = f", compared with {job.before.compared_name}" if job.before else ""
    prompt = PROMPT.format(period=job.period.label, compare=compare, better=facts[0], trend=facts[1], behind=facts[2])
    lines, failed = split(_ask(model, prompt, slot, words=380)), []
    for at, fact in enumerate(facts):
        for attempt in range(TRIES + 1):
            reason = reason_against(at, lines[at], job)
            if reason is None:
                break
            failed.append(f"{at + 1}: {reason} | {lines[at]}")
            if attempt < TRIES:
                lines[at] = _tidy(_ask(model, _again(ONE_LINE.format(fact=fact), lines[at], reason), slot, attempt))
            else:
                lines[at] = fact
    details = [{"topic": "story", "text": text, "quote": when} for when, text in job.stories]
    details += [{"topic": c.topic, "quote": choose_quote(model, c, slot)} for c in job.complaints]
    return "\n".join(lines), json.dumps(details, ensure_ascii=False), failed


def choose_quote(model: Labeler, complaint: Complaint, slot: int) -> str | None:
    """The review that shows the problem best. The model only picks a letter, so the words are the reviewer's own."""
    if len(complaint.quotes) < 2:
        return next(iter(complaint.quotes), None)
    letters = string.ascii_uppercase[: len(complaint.quotes)]
    reviews = "\n".join(f"{c}. {q}" for c, q in zip(letters, complaint.quotes))
    chance = _letters(model, CHOOSE.format(reviews=reviews, claim=complaint.claim), slot)
    return complaint.quotes[max(range(len(letters)), key=lambda i: chance.get(letters[i], 0.0))]


def write_all(model: Labeler, jobs: list[Job]) -> pd.DataFrame:
    def work(slot: int) -> list[dict]:
        rows = []
        for job in jobs[slot::SLOTS]:
            text, details, failed = write(model, job, slot)
            rows.append(
                {
                    "grain": job.period.grain, "start": job.period.start.isoformat(), "facts": fingerprint(job.answers),
                    "words": job.words, "text": text, "details": details, "writer": WRITER, "failed": json.dumps(failed, ensure_ascii=False),
                }
            )  # fmt: skip
        return rows

    with ThreadPoolExecutor(SLOTS) as pool:
        return pd.DataFrame([row for part in pool.map(work, range(SLOTS)) for row in part])


@dataclass(frozen=True)
class Point:
    """One complaint in the answer to the last question, or something that stood out."""

    label: str
    rate: metrics.Rate | None = None  # None for something that stood out
    parts: tuple[metrics.Rate, ...] = ()  # what exactly is wrong, biggest first
    names: tuple[str, ...] = ()  # what to call them
    quote: str | None = None
    text: str = ""


@dataclass(frozen=True)
class Shown:
    answers: tuple[tuple[str, str], ...]  # the first three questions and their answers
    points: tuple[Point, ...]  # the answer to the last one: the main complaints, biggest first
    rest: tuple[Point, ...]  # the other complaints
    by_ai: bool
    words: list[list]


def show(done: pd.DataFrame, df: pd.DataFrame, periods: list[Period], period: Period) -> Shown:
    """What the page displays for a period. The numbers of the last question always come from the data."""
    before = compared_with(periods, period)
    compared = metrics.compare(df, period, before)
    if compared is None:
        return Shown((), (), (), False, [])
    found = _answers(df, periods, period, compared)
    rows = done[(done["grain"] == period.grain) & (done["start"] == pd.Timestamp(period.start)) & (done["facts"] == fingerprint(found))]
    row = next(rows.dropna(subset=["text", "details"]).itertuples(), None)
    lines = row.text.split("\n") if row else [" ".join(f.sentence for f in part) for part in found[:3]]
    saved = json.loads(row.details) if row else []
    points = [
        Point(f"Stood out in the week of {d['quote']}" if d["quote"] else "Stood out", text=d["text"]) for d in saved if d["topic"] == "story"
    ]
    quotes = {d["topic"]: d["quote"] for d in saved if d["topic"] != "story"}
    main = quotes or [c.topic for c in _complaints(compared, metrics.negative(metrics.within(df, period)))]
    counted = [_point(compared, t, quotes.get(t.name) if quotes else None) for t in compared.topics if t.count]
    points += [p for p in counted if p.rate.name in main]
    rest = [p for p in counted if p.rate.name not in main]
    return Shown(tuple(zip(QUESTIONS, lines)), tuple(points), tuple(rest), row is not None, json.loads(row.words) if row else [])


def _point(compared: metrics.Comparison, topic: metrics.Rate, quote: str | None) -> Point:
    parts = compared.details[topic.name][:MAX_PARTS]
    return Point(metrics.TOPIC_LABELS[topic.name], topic, parts, tuple(metrics.DETAIL_LABELS[topic.name, p.name] for p in parts), quote)


def exactly(point: Point, share: Callable[[metrics.Rate, bool], str], most: int = MAX_PARTS) -> str:
    """'mostly buffering, freezing or lag (9.12%); also a black screen (2.10%)'. A change is only named if it's clear."""
    parts = point.parts[:most]
    if not parts:
        return ""
    if parts[0].count == point.rate.count:
        return point.names[0]  # its share is the topic's own
    said = [f"{name} ({share(part, part.clear)})" for name, part in zip(point.names, parts)]
    if len(point.parts) > 1 and point.parts[0].count == point.parts[1].count:
        return " and ".join(said) if len(said) < 3 else f"{'; '.join(said[:-1])}; and {said[-1]}"
    how = "mostly" if parts[0].count * 2 > point.rate.count else "most often"
    return f"{how} {said[0]}" + (f"; also {' and '.join(said[1:])}" if said[1:] else "")


def moved(rate: metrics.Rate) -> str:
    """'up 1.08 pp', or nothing if there's nothing to compare with."""
    if rate.change is None:
        return ""
    return "no change" if abs(rate.change) < 0.005 else f"{'up' if rate.change > 0 else 'down'} {abs(rate.change):.2f} pp"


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
