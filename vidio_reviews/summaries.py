"""The summary at the top of the dashboard, written by Sahabat-AI for every period.

The numbers come from `metrics.facts`, so the model only has to copy them. Every
text is checked: each number must be one of the facts, with the right direction
and topic beside it, and each name must be in what the model was given. If the
data changes later, or no text passes, the page shows the plain facts instead.
"""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from vidio_reviews import metrics, stories
from vidio_reviews.label import MODEL, Labeler
from vidio_reviews.metrics import Fact, Number
from vidio_reviews.periods import Period, all_periods, compared_with

TRIES = 5
SLOTS = 2
RECENT = {"Daily": 21, "Weekly": 6, "Quarterly": 2, "Yearly": 2}  # periods the daily job looks at

PROMPT = """You write the short summary at the top of a dashboard about Google Play reviews of Vidio, an Indonesian \
streaming app. It covers {period}.

Facts (all correct):
{facts}

{context}

Write one paragraph of 3 to 5 short sentences in plain English.
- {compare}
- Include how many reviews there were, the average stars, and the share that was negative, with how each one changed.
- Say what the biggest complaint was. If something special happened, tell what it was, by name.
- Copy numbers exactly as in the facts, with all their decimals. Never calculate, round or add a number.
- Complaints are what reviewers say, not proven facts, so write "reviewers said" or "people complained".
- Don't guess causes, don't give advice, and don't use quotes, lists or headings."""
WRITER = "sahabat-ai-9b-" + hashlib.sha256((MODEL[1] + PROMPT).encode()).hexdigest()[:8]

UP = r"\b(up|more|rose|rise|risen|rising|increas\w*|higher|grew|grown|growth|gained?|climb\w*|improv\w*|jump\w*)\b"
DOWN = r"\b(down|fewer|less|fell|fall\w*|drop\w*|decreas\w*|declin\w*|lower\w*|shrank)\b"
LABELS = sorted(metrics.TOPIC_LABELS.values(), key=len, reverse=True)
KNOWN = stories.KNOWN | {w.casefold() for label in LABELS for w in re.findall(r"\w+", label)} | {
    "reviewers", "people", "sahabat-ai", "q1", "q2", "q3", "q4", "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug",
    "sep", "oct", "nov", "dec", "january", "february", "march", "april", "june", "july", "august", "september", "october",
    "november", "december", "week", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}  # fmt: skip


@dataclass(frozen=True)
class Job:
    period: Period
    facts: list[Fact]
    context: str
    sources: list[str] = field(default_factory=list)
    words: str = "[]"


def fingerprint(facts: list[Fact]) -> str:
    return hashlib.md5("\n".join(f.sentence for f in facts).encode()).hexdigest()[:12]


def _nearest(pattern: str, sentence: str, at: int) -> str | None:
    """The match closest to a position; words just before a number win over words after it."""
    found = [(at - m.end() if m.end() <= at else (m.start() - at) * 1.2, m.group()) for m in re.finditer(pattern, sentence, re.I)]
    return min(found)[1] if found else None


def problem(text: str, facts: list[Fact], sources: list[str], period: Period, before: Period | None) -> str | None:
    """Why a text can't be used, or None if it's fine."""
    if not 80 <= len(text) <= 900:
        return f"length {len(text)}"
    if not text.endswith((".", "!")):
        return "not finished"
    if re.search(r"[*#•]", text):
        return "has formatting"
    numbers = [n for f in facts for n in f.numbers]
    given = " ".join([*sources, period.label, period.title, before.compared_name if before else "", *(f.sentence for f in facts)])
    lowered = given.casefold()
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text):
        for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", sentence):
            value = m.group().rstrip(",")
            matches = [n for n in numbers if n.text == value]
            if not matches:
                named = re.search(r"([A-Za-z]+)[ -]$", sentence[: m.start()])
                if named and f"{named.group(1)} {value}".casefold() in lowered:
                    continue  # part of a name or date, such as Byon Combat 3 or week 49
                return f"unknown number {value}"
            if not any(_fits(n, sentence, m.start(), m.end()) for n in matches):
                return f"wrong words around {value}"
        for word in re.findall(r"[^\W\d_][\w'’-]*", sentence)[1:]:
            plain = re.sub(r"['’]s$", "", word).casefold()
            if word[0].isupper() and plain not in KNOWN and plain not in lowered and stories.SAME.get(plain, plain) not in lowered:
                return f"unknown name {word}"
    for kind in ("reviews", "stars", "negative"):
        needed = next((n.text for n in numbers if n.kind == kind), None)
        if needed and needed not in text:
            return f"left out {kind}"
    changes = [n.text for n in numbers if n.up is not None and n.kind == "other"]
    if before and sum(c in text for c in changes) < min(2, len(changes)):
        return "doesn't compare with the period before"
    return None


def _fits(number: Number, sentence: str, start: int, end: int) -> bool:
    around = sentence[max(0, start - 60) : end + 60].casefold()
    if number.kind == "reviews" and "review" not in around:
        return False
    if number.kind == "stars" and not re.search(r"star|rating|average", around):
        return False
    if number.kind == "negative" and ("negative" not in around or _nearest("negative|positive", sentence, start) == "positive"):
        return False
    if number.topic:
        near = _nearest("|".join(re.escape(t) for t in LABELS), sentence, start)
        if near and near.casefold() != number.topic.casefold():
            return False
    if number.up is not None:
        direction = _nearest(f"{UP}|{DOWN}", sentence, start)
        if direction is None or bool(re.fullmatch(UP, direction, re.I)) != number.up:
            return False
    return True


def _story(told: pd.DataFrame, period: Period) -> pd.Series | None:
    match = told[(told["grain"] == period.grain) & (told["start"] == pd.Timestamp(period.start))]
    return match.iloc[0] if len(match) else None


def make_job(df: pd.DataFrame, told: pd.DataFrame, period: Period, before: Period | None) -> Job:
    found = metrics.facts(df, period, before)
    if period.grain in ("Quarterly", "Yearly"):
        weeks = told[(told["grain"] == "Weekly") & (told["start"] >= pd.Timestamp(period.start))]
        weeks = weeks[weeks["start"] + pd.Timedelta(days=6) <= pd.Timestamp(period.end)].nlargest(3, "mentions").sort_values("start")
        lines = [f"- In the week of {s.day} {s:%b}: {t}" for s, t in zip(weeks["start"], weeks["text"])]
        if lines:
            return Job(period, found, "What stood out:\n" + "\n".join(lines), lines)
    elif (row := _story(told, period)) is not None:
        return Job(period, found, f"What stood out: {row['text']}", [row["text"]], row["words"])
    # Nothing special: a few typical reviews, so the text can say what the complaint looked like.
    bad = metrics.negative(metrics.within(df, period))
    top = bad.loc[bad["topic"] != "other", "topic"].value_counts()
    typical = bad[bad["topic"] == top.index[0]] if len(top) else bad.iloc[:0]
    typical = typical[typical["content"].str.split().str.len() >= 4]
    order = typical["review_id"].map(lambda i: hashlib.md5(i.encode()).hexdigest()).sort_values().index
    texts = [" ".join(t.split())[:200] for t in typical.loc[order, "content"].head(8)]
    if not texts:
        return Job(period, found, "Nothing special stood out.")
    listed = "\n".join(f"- {t}" for t in texts)
    return Job(period, found, f"Nothing special stood out. Some typical reviews about the biggest complaint, in Indonesian:\n{listed}", texts)


def pending(df: pd.DataFrame, done: pd.DataFrame, told: pd.DataFrame, end: date, everything: bool = False) -> list[tuple[Job, Period | None]]:
    """Periods whose summary is missing, or was written for other numbers."""
    have = done[done["writer"] == WRITER]
    have = set(zip(have["grain"], have["start"].dt.date, have["facts"]))
    jobs = []
    for grain, recent in RECENT.items():
        periods = all_periods(grain, end)
        for period in periods if everything else periods[-recent:]:
            before = compared_with(periods, period)
            job = make_job(df, told, period, before)
            if job.facts and (grain, period.start, fingerprint(job.facts)) not in have:
                jobs.append((job, before))
    return jobs


def write(model: Labeler, job: Job, before: Period | None, slot: int = 0) -> tuple[str | None, list[str]]:
    compare = (
        f"Compare it with {before.compared_name}: is it better or worse, and what changed the most?"
        if before
        else "There is no earlier period to compare with, so don't compare."
    )
    listed = "\n".join(f"- {f.sentence}" for f in job.facts)
    prompt = PROMPT.format(period=job.period.label, facts=listed, context=job.context, compare=compare)
    failed = []
    for attempt in range(TRIES):
        answer = model.complete(
            {
                "prompt": f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n",
                "n_predict": 260,
                "temperature": 0.2 * attempt,
                "seed": attempt,
                "cache_prompt": True,
                "id_slot": slot,
            }
        )
        text = re.sub(r'["“”]', "", " ".join(answer["content"].split()))
        reason = problem(text, job.facts, job.sources, job.period, before)
        if reason is None:
            return text, failed
        failed.append(f"{reason} | {text}")
    return None, failed


def write_all(model: Labeler, jobs: list[tuple[Job, Period | None]]) -> pd.DataFrame:
    def work(slot: int) -> list[dict]:
        rows = []
        for job, before in jobs[slot::SLOTS]:
            text, failed = write(model, job, before, slot)
            rows.append(
                {
                    "grain": job.period.grain, "start": job.period.start.isoformat(), "facts": fingerprint(job.facts),
                    "words": job.words, "text": text, "writer": WRITER, "failed": json.dumps(failed, ensure_ascii=False),
                }
            )  # fmt: skip
        return rows

    with ThreadPoolExecutor(SLOTS) as pool:
        return pd.DataFrame([row for part in pool.map(work, range(SLOTS)) for row in part])


@dataclass(frozen=True)
class Shown:
    text: str
    by_ai: bool
    words: list[list]


def show(done: pd.DataFrame, df: pd.DataFrame, period: Period, before: Period | None) -> Shown:
    """What the page displays for a period."""
    found = metrics.facts(df, period, before)
    if not found:
        return Shown("Nobody wrote a review in this period.", False, [])
    row = done[(done["grain"] == period.grain) & (done["start"] == pd.Timestamp(period.start)) & (done["facts"] == fingerprint(found))]
    if len(row) and isinstance(row.iloc[0]["text"], str):
        return Shown(row.iloc[0]["text"], True, json.loads(row.iloc[0]["words"]))
    return Shown(" ".join(f.sentence for f in found), False, [])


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
