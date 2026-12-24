"""What stood out in a day or a week, and what people were saying about it.

First, plain counting finds words that suddenly became common, such as the name
of a match. Then Sahabat-AI reads only the reviews that use them and explains
what they were about. Its text is checked before it's kept: no numbers, and no
name that isn't in those reviews. Most periods have no story, and that's fine.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass
from datetime import date, timedelta

import pandas as pd

from vidio_reviews.label import MODEL, Labeler
from vidio_reviews.periods import Period, all_periods

BEFORE_DAYS = 182  # "usual" means the half year before
MIN_BEFORE = 500  # reviews needed to know what's usual
TIMES_USUAL, FAR_ABOVE_USUAL = 8, 20
MIN_MENTIONS = {"Daily": 5, "Weekly": 6}  # one fewer is enough for a word far above usual
MAX_WORDS, MAX_REVIEWS = 5, 30
TRIES = 3

PROMPT = """Below are Google Play reviews of Vidio, an Indonesian streaming app, all from the same {span}. \
They are written in Indonesian, often in slang. They were picked because these words suddenly became common: {words}.

Reviews:
{reviews}

In 1 or 2 short, plain English sentences, explain what people were talking about and what they were unhappy or happy about.
- Start with "People".
- Name the match, show, channel or event if the reviews do, spelled exactly the same way.
- Use only what the reviews say. Don't guess the cause, and don't give advice.
- If they are reacting to something that happened to someone else, say so. Never name private people.
- Don't use amounts, dates or quotes. Don't describe Vidio, and don't mention the words above as words.
- If the reviews aren't about the same thing, answer only: NOTHING"""
WRITER = "sahabat-ai-9b-" + hashlib.sha256((MODEL[1] + PROMPT).encode()).hexdigest()[:8]

# Insults and fillers say how people felt, not what happened.
IGNORE = {
    "anj", "anjing", "anjg", "tolol", "goblok", "gblk", "bego", "busuk", "sampah", "jelek", "buruk", "payah", "parah",
    "bagus", "baguss", "bagusss", "mantap", "ttp", "gini", "kek", "yah", "akan", "saja", "tetap", "disini", "emang",
    "vidio", "video", "videonya", "vidionya", "aplikasi", "aplikasinya", "apk", "dari", "selalu", "masih", "lebih",
    "mohon", "best", "bukan", "guna", "gara", "skrng", "gajelas", "gabisa", "tengah", "telah", "cara", "saran", "cocok",
    "semenjak", "biasanya", "ngotak", "kesel", "karena", "tiba", "masa", "premium",
    "januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus", "september", "oktober", "november",
    "desember", "hari", "sekarang", "terlalu", "dapat", "susah", "pula", "suruh", "niat",
}  # fmt: skip
# Stories that turned out wrong when compared with the reviews. The dashboard never shows them.
HIDDEN = {
    # People reacted to news about one family's fine; the texts say they were fined themselves.
    ("Weekly", "2025-08-25"), ("Daily", "2025-08-26"), ("Daily", "2025-08-28"),
    # HSS is a boxing event, not a feature, and Bakuhantam is part of its name.
    ("Daily", "2025-11-09"), ("Daily", "2025-11-10"),
    # "Open BO" is the title of a Vidio series, not adult ads.
    ("Daily", "2023-02-22"), ("Weekly", "2023-02-20"),
}  # fmt: skip
SLANG = r"\b([a-z]{3,}2|patah|jelek|pulsa|langganan|paket|saldo|lemot|gratis|iklan|nonton|bayar|siaran)\b"  # left in Indonesian by mistake
# Capitalized words that are fine without being in the reviews, and translations.
KNOWN = {"vidio", "google", "play", "store", "indonesian", "indonesia", "english", "tv", "app", "ads", "i", "wifi", "wi-fi"}
SAME = {
    "world": "dunia", "cup": "piala", "league": "liga", "premier": "inggris", "italian": "italia", "olympics": "olimpiade",
    "olympic": "olimpiade", "national": "timnas", "champions": "ucl", "uefa": "ucl", "fifa": "piala", "iraq": "irak",
    "english": "inggris", "tvs": "tv",
}  # fmt: skip


@dataclass(frozen=True)
class Word:
    word: str
    mentions: int
    usual: float


def words_in(text: str | None) -> set[str]:
    return set(re.findall(r"[a-z][a-z0-9]{2,}", (text or "").lower()))


def standout_words(reviews: pd.DataFrame, period: Period) -> list[Word]:
    """Words used far more than in the half year before, most used first."""
    start = pd.Timestamp(period.start)
    now = reviews[reviews["day"].between(start, pd.Timestamp(period.end))]
    before = reviews[(reviews["day"] < start) & (reviews["day"] >= start - timedelta(BEFORE_DAYS))]
    if len(before) < MIN_BEFORE or now.empty:
        return []
    count = Counter(w for text in now["content"] for w in words_in(text))
    usual = Counter(w for text in before["content"] for w in words_in(text))
    found = []
    for word, mentions in count.items():
        expected = len(now) * (usual[word] + 0.5) / (len(before) + 1)
        needed = MIN_MENTIONS[period.grain] - (mentions >= FAR_ABOVE_USUAL * expected)
        if word not in IGNORE and mentions >= needed and mentions >= TIMES_USUAL * expected:
            found.append(Word(word, mentions, round(expected, 2)))
    return sorted(found, key=lambda w: (-w.mentions, w.word))[:MAX_WORDS]


def reviews_about(reviews: pd.DataFrame, period: Period, words: list[Word]) -> pd.DataFrame:
    inside = reviews[reviews["day"].between(pd.Timestamp(period.start), pd.Timestamp(period.end))]
    names = {w.word for w in words}
    return inside[[bool(words_in(text) & names) for text in inside["content"]]]


def tidy(text: str) -> str:
    text = re.sub(r'["“”]', "", " ".join(text.split()))
    text = " ".join(dict.fromkeys(re.split(r"(?<=[.!?])\s+", text)))  # it sometimes repeats a sentence
    return re.sub(r"^(These people|These users|These reviewers|The users|Users|They)\b", "People", text)


def problem(text: str, sources: list[str]) -> str | None:
    """Why a text can't be used, or None if it's fine."""
    if text.upper().startswith("NOTHING"):
        return "nothing"
    if not 40 <= len(text) <= 500:
        return f"length {len(text)}"
    if slang := re.search(SLANG, text):
        return f"not translated: {slang.group()}"
    lowered = [" ".join(s.casefold().split()) for s in sources]
    # Numbers are only fine inside a name the reviews use, such as Trans7 or Byon Combat 3.
    for number in re.finditer(r"([A-Za-z]+)[ -]?\d+", text):
        if any(number.group().casefold() in s for s in lowered):
            text = text.replace(number.group(), number.group(1))
    if re.search(r"\d", text):
        return "has a number"
    if not text.endswith((".", "!")):
        return "not finished"
    if re.search(r"[*#]|\b(these|the) words?\b", text):
        return "has formatting or talks about words"
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        for word in re.findall(r"[^\W\d_][\w'’-]*", sentence)[1:]:
            plain = re.sub(r"['’]s$", "", word).casefold()
            if not word[0].isupper() or plain in KNOWN:
                continue
            if not any(plain in s or SAME.get(plain, plain) in s for s in lowered):
                return f"name not in the reviews: {word}"
    return None


def write(model: Labeler, reviews: pd.DataFrame, period: Period, words: list[Word], slot: int = 0) -> tuple[str | None, list[str]]:
    """The first text that passes the checks, and why earlier ones failed."""
    about = reviews_about(reviews, period, words)
    texts = about["content"].str.split().str.join(" ").drop_duplicates()
    order = texts.map(lambda t: hashlib.md5(t.encode()).hexdigest()).sort_values().index  # a repeatable random sample
    chosen = texts.loc[order].head(MAX_REVIEWS).str.slice(0, 250).tolist()
    prompt = PROMPT.format(
        span="day" if period.grain == "Daily" else "week",
        words=", ".join(w.word for w in words),
        reviews="\n".join(f"- {t}" for t in chosen),
    )
    failed = []
    for attempt in range(TRIES):
        answer = model.complete(
            {
                "prompt": f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n",
                "n_predict": 130,
                "temperature": 0.3 * attempt,
                "seed": attempt,
                "id_slot": slot,
            }
        )
        text = tidy(answer["content"])
        reason = problem(text, chosen)
        if reason is None:
            return text, failed
        failed.append(f"{reason} | {text}")
        if reason == "nothing":
            break
    return None, failed


def tellable(found: pd.DataFrame) -> pd.DataFrame:
    """Stories with a text that wasn't found to be wrong."""
    found = found.dropna(subset="text")
    hidden = [(g, f"{d:%Y-%m-%d}") in HIDDEN for g, d in zip(found["grain"], pd.to_datetime(found["start"]))]
    return found[~pd.Series(hidden, index=found.index, dtype=bool)]


def pending(reviews: pd.DataFrame, stories: pd.DataFrame, end: date, recent: int | None = 21) -> list[tuple[Period, list[Word]]]:
    """Finished days and weeks where something stood out and no current story exists yet.

    The daily job only looks at the last few weeks; pass `recent=None` for everything.
    """
    current = stories[stories["writer"] == WRITER]
    done = set(zip(current["grain"], current["start"].dt.date))
    found = []
    for grain in ("Weekly", "Daily"):
        for period in all_periods(grain, end):
            old = recent is not None and (end - period.end).days > recent
            if not (old or period.so_far or (grain, period.start) in done):
                if words := standout_words(reviews, period):
                    found.append((period, words))
    return found


def write_all(model: Labeler, reviews: pd.DataFrame, todo: list[tuple[Period, list[Word]]]) -> pd.DataFrame:
    """Runs on a GPU, from the notebook."""
    slots = 2

    def work(slot: int) -> list[dict]:
        rows = []
        for period, words in todo[slot::slots]:
            text, _ = write(model, reviews, period, words, slot)
            rows.append(
                {
                    "grain": period.grain,
                    "start": period.start.isoformat(),
                    "words": json.dumps([astuple(w) for w in words]),
                    "mentions": words[0].mentions,
                    "text": text,
                    "writer": WRITER,
                }
            )
        return rows

    with ThreadPoolExecutor(slots) as pool:
        return pd.DataFrame([row for part in pool.map(work, range(slots)) for row in part])


def save(new: pd.DataFrame) -> int:
    from vidio_reviews import store

    if set(new["writer"]) != {WRITER}:
        raise ValueError("these stories were made with a different model or prompt")
    return store.save_stories(new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--import", dest="file", required=True, help="CSV made by the notebook")
    print(save(pd.read_csv(parser.parse_args().file)), "stories")


if __name__ == "__main__":
    main()
