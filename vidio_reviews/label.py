"""Label reviews with Sahabat-AI, through llama.cpp.

This runs inside `labeling/sahabat_ai_labeling.ipynb` on a Kaggle GPU, both for
the full history and for the daily job. To load a file the notebook made:

    python -m vidio_reviews.label --import sahabat_labels.csv

Each question reads the probabilities of the letters A, B, C... as the next
token. No text is generated, so there is nothing to parse and every label comes
with a confidence.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import string
import subprocess
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("VIDIO_CACHE", Path.home() / ".cache" / "vidio-reviews"))

MODEL = (
    "https://huggingface.co/gmonsoon/gemma2-9b-cpt-sahabatai-v1-instruct-GGUF/resolve/"
    "7d9ca621fccd8ea668c64d4e221bd7b5969646ac/gemma2-9b-cpt-sahabatai-v1-instruct.Q4_K_M.gguf",
    "d66772251598d63ff1c715e4fd7dbe4adc55cc69d8c5950146a5b5fe98a1d772",
)
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13559/"
BUILDS = {
    "cpu": [
        ("llama-b13559-bin-ubuntu-x64.tar.gz", "d631ae492143ce7c059d2625c33a729a91aa22a75b2c14392dee2ccea6b79ecb"),
    ],
    "cuda": [
        ("llama-b13559-bin-ubuntu-cuda-12.8-x64.tar.gz", "5b23cabc5acf5f92f1846396770c2b266179f369254a864a975f648bdb150610"),
        ("cudart-llama-b13559-bin-ubuntu-cuda-12.8-x64.tar.gz", "c2d27656c0d9b921807b20088f88a215d557a26c3359cb093dc3aa476ba91559"),
    ],
    "mac": [
        ("llama-b13559-bin-macos-arm64.tar.gz", "59fdff6b7407771bbeb3cfe7122fcb908193905ff8b2046467a87391c9f19d44"),
    ],
}

TOPICS = json.loads((HERE / "topics.json").read_text(encoding="utf-8"))
SENTIMENTS = [
    {"key": "positive", "definition": "Penulis puas atau memuji"},
    {"key": "neutral", "definition": "Pertanyaan, saran, atau campuran pujian dan keluhan yang seimbang"},
    {"key": "negative", "definition": "Penulis kecewa, marah, atau mengeluh"},
    # "Vidio", a name or random letters. Without its own choice, the model calls these negative.
    {"key": "none", "definition": "Teks tidak menyampaikan pendapat apa pun tentang aplikasi", "means": "neutral"},
]
NONE = {"key": "none", "definition": "Tidak ada topik lain yang disebut dengan jelas"}
QUESTIONS = {
    "topic": ("Pilih SATU topik yang menjadi masalah atau pesan utama ulasan ini.", TOPICS),
    "sentiment": ("Pilih sentimen ulasan ini berdasarkan isi teksnya.", SENTIMENTS),
    "extra": (
        "Topik utama ulasan ini sudah dipilih. Pilih satu topik LAIN yang juga disebut dengan jelas "
        "dalam ulasan, atau pilih bahwa tidak ada topik lain.",
        [*TOPICS, NONE],
    ),
}

SINCE = "2022-12-31 17:00"  # UTC, so midnight on 1 January 2023 in Jakarta
MAX_EXTRA = 2  # topics besides the main one
MIN_EXTRA_CONF = 0.7  # below this, extra topics are often wrong
# Defined as opposites (paid but it doesn't work, or unhappy about paying), so
# tagging both is nearly always a mistake.
OPPOSITE = {"payment": "subscription", "subscription": "payment"}
CONTEXT = 1536  # tokens per slot
LABEL_COLUMNS = [
    "review_id", "content_hash", "labeler", "topic", "topic_conf", "sentiment", "sentiment_conf",
    "topic2", "topic2_conf", "topic3", "topic3_conf",
]  # fmt: skip


def build_prompt(question: str, review: str, chosen: tuple[str, ...] = ()) -> str:
    """The review comes last so everything before it is computed only once."""
    ask, options = QUESTIONS[question]
    choices = "\n".join(
        f"{letter}. {o.get('label', o['key'])}: {o['definition']}"
        for letter, o in zip(string.ascii_uppercase, options)
    )
    names = ", ".join(t["label"] for t in TOPICS if t["key"] in chosen)
    already = f"\n\nTopik yang sudah dipilih: {names}" if chosen else ""
    # llama.cpp adds the start-of-text token itself.
    return (
        "<start_of_turn>user\n"
        f"Berikut ulasan pengguna aplikasi streaming Vidio di Google Play Store. {ask}\n\n"
        f'{choices}\n\nJawab hanya dengan satu huruf.\n\nUlasan: """{review}"""{already}'
        "<end_of_turn>\n<start_of_turn>model\n"
    )


# Changes whenever the model, topics or wording change, so stale labels are found.
LABELER = "sahabat-ai-9b-" + hashlib.sha256(
    "".join([MODEL[1], *(build_prompt(q, "") for q in QUESTIONS)]).encode()
).hexdigest()[:8]


def content_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


def pick(question: str, top_logprobs: list[dict], exclude: tuple[str, ...] = ()) -> tuple[str, float]:
    """Best option and its share of the probability among the valid letters.

    An option that `means` another one is saved as that one, and their shares are added up.
    """
    options = QUESTIONS[question][1]
    letters = [c for c, o in zip(string.ascii_uppercase, options) if o["key"] not in exclude]
    probs = {t["token"]: math.exp(t["logprob"]) for t in top_logprobs if t["token"] in letters}
    if not probs:
        raise ValueError(f"no valid answer among {[t['token'] for t in top_logprobs[:5]]}")
    means = {c: o.get("means", o["key"]) for c, o in zip(string.ascii_uppercase, options)}
    best = means[max(probs, key=probs.get)]
    return best, round(sum(p for c, p in probs.items() if means[c] == best) / sum(probs.values()), 4)


def download(url: str, sha256: str) -> Path:
    path = CACHE / url.rsplit("/", 1)[-1]
    if path.exists():
        return path
    CACHE.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    print("downloading", path.name, flush=True)
    with urllib.request.urlopen(url, timeout=60) as src, open(temp, "wb") as dst:
        while chunk := src.read(1 << 20):
            digest.update(chunk)
            dst.write(chunk)
    if digest.hexdigest() != sha256:
        temp.unlink()
        raise RuntimeError(f"{path.name} is corrupted or has changed")
    temp.replace(path)
    return path


def default_build() -> str:
    if platform.system() == "Darwin":
        return "mac"
    return "cuda" if shutil.which("nvidia-smi") else "cpu"


class Labeler:
    """Runs llama-server for as long as the `with` block lasts."""

    def __init__(self, build: str | None = None, model: tuple[str, str] | None = None, port: int = 8377,
                 context: int = CONTEXT, slots: int | None = None):  # fmt: skip
        self.build = build or default_build()
        self.model = model or MODEL
        self.url = f"http://127.0.0.1:{port}"
        # Each question keeps its own slots, so its instructions stay cached.
        self.workers = 1 if self.build == "cpu" else 4
        self.port = port
        self.context = context
        self.slots = slots or self.workers * len(QUESTIONS)

    def __enter__(self):
        folder = CACHE / f"llama-b13559-{self.build}"
        for name, sha in BUILDS[self.build]:
            archive = download(LLAMA + name, sha)
            if not (folder / f"{name}.ok").exists():
                with tarfile.open(archive) as tar:
                    tar.extractall(folder, filter="data")
                (folder / f"{name}.ok").touch()
        binary = next(folder.rglob("llama-server"))
        libraries = {str(p.parent) for p in folder.rglob("*.so*")}
        env = os.environ | {
            "LD_LIBRARY_PATH": ":".join([*sorted(libraries), os.environ.get("LD_LIBRARY_PATH", "")])
        }
        if self.build == "cuda":
            found = subprocess.run([binary, "--list-devices"], env=env, capture_output=True, text=True)
            if "CUDA" not in found.stdout + found.stderr:
                raise RuntimeError(f"llama.cpp can't see the GPU:\n{found.stdout}{found.stderr}")
        model = download(*self.model)
        self.log = open(CACHE / "server.log", "w+")
        self.process = subprocess.Popen(
            [binary, "-m", model, "--port", str(self.port), "--host", "127.0.0.1",
             "-c", str(self.context * self.slots), "-np", str(self.slots), "--no-webui",
             "--swa-full",  # without this, Gemma 2 recomputes the instructions for every review
             "-ngl", "0" if self.build == "cpu" else "99"],
            env=env, stdout=self.log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        try:
            self._wait_until_ready()
        except BaseException:
            self.__exit__()
            raise
        return self

    def _wait_until_ready(self) -> None:
        for _ in range(600):
            if self.process.poll() is not None:
                break
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5):
                    return
            except OSError:
                time.sleep(1)
        self.log.seek(0)
        raise RuntimeError("llama-server did not start:\n" + self.log.read()[-3000:])

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait(timeout=30)
        self.log.close()

    def complete(self, body: dict) -> dict:
        request = urllib.request.Request(
            self.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)

    def _ask(self, question: str, review: str, worker: int, chosen: tuple[str, ...] = ()) -> tuple[str, float]:
        body = {
            "prompt": build_prompt(question, review, chosen),
            "n_predict": 1,
            "temperature": 0,
            "n_probs": 50,
            "cache_prompt": True,
            "id_slot": list(QUESTIONS).index(question) * self.workers + worker,
        }
        answer = self.complete(body)
        # "Other" means no clear topic, so it can never be an extra one.
        exclude = (*chosen, "other", *(OPPOSITE[c] for c in chosen if c in OPPOSITE)) if chosen else ()
        return pick(question, answer["completion_probabilities"][0]["top_logprobs"], exclude)

    def _label_one(self, review: str, worker: int) -> tuple:
        topic = self._ask("topic", review, worker)
        sentiment = self._ask("sentiment", review, worker)
        extras: list[tuple[str, float]] = []
        while topic[0] != "other" and len(extras) < MAX_EXTRA:
            extra = self._ask("extra", review, worker, (topic[0], *(e[0] for e in extras)))
            if extra[0] == "none" or extra[1] < MIN_EXTRA_CONF:
                break
            extras.append(extra)
        extras += [(None, None)] * (MAX_EXTRA - len(extras))
        return (*topic, *sentiment, *(value for extra in extras for value in extra))

    def label(self, reviews: pd.DataFrame) -> pd.DataFrame:
        """Label a frame with `review_id` and `content`."""
        rows = list(zip(reviews["review_id"], reviews["content"]))

        def run(worker: int) -> list[tuple]:
            return [
                (rid, content_hash(text), LABELER, *self._label_one(text, worker))
                for rid, text in rows[worker :: self.workers]
            ]

        with ThreadPoolExecutor(self.workers) as pool:
            parts = list(pool.map(run, range(self.workers)))
        return pd.DataFrame([row for part in parts for row in part], columns=LABEL_COLUMNS)


def eligible(reviews: pd.DataFrame) -> pd.DataFrame:
    """Every review since 2023 that has any text.

    Short ones count too: they are mostly happy ("bagus"), so leaving them out
    makes the app look worse than it is.
    """
    text = reviews["content"].fillna("")
    keep = (reviews["created_at"] >= SINCE) & (text.str.strip() != "")
    return reviews[keep].assign(content_hash=text[keep].map(content_hash))


def pending(reviews: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Eligible reviews that are new, edited, or labeled by an older version, newest first."""
    current = labels[labels["labeler"] == LABELER]
    done = set(zip(current["review_id"], current["content_hash"]))
    todo = eligible(reviews)
    mask = [key not in done for key in zip(todo["review_id"], todo["content_hash"])]
    return todo[mask].sort_values("created_at", ascending=False)


def save(new: pd.DataFrame) -> dict[str, int]:
    """Store labels in the monthly file of their review's date."""
    from vidio_reviews import store

    if set(new["labeler"]) != {LABELER}:
        raise ValueError("these labels were made with a different model or topic list")
    reviews = store.load_reviews()
    return store.upsert_labels(new.merge(reviews[["review_id", "created_at"]], on="review_id"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--import", dest="file", required=True, help="CSV made by the notebook")
    print(save(pd.read_csv(parser.parse_args().file)))


if __name__ == "__main__":
    main()
