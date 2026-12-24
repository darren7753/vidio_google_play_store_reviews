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
# Choices the model needs but nobody else sees. Each is saved as the one it `means`: without a place of
# their own, downloads went to Buffering, "Vidio" to negative, and "bagus tapi banyak iklan" anywhere.
UNNAMED_TOPICS = [
    {"key": "feature", "definition": "Fitur aplikasi: mengunduh (download), menyimpan ke galeri, rekam layar, kecepatan video, komentar, atau boros kuota", "means": "other", "label": "Features & downloads"},
    {"key": "unclear", "definition": "Huruf acak, tidak bisa dimengerti, atau tidak tentang aplikasi Vidio", "means": "other", "label": "Unclear"},
]
SENTIMENTS = [
    {"key": "negative", "definition": "Mengeluh, kecewa, marah, menyindir, atau melaporkan masalah, tanpa pujian; termasuk keluhan yang ditulis sebagai pertanyaan atau permintaan"},
    {"key": "positive", "definition": "Hanya memuji, puas, atau berterima kasih, termasuk pujian singkat atau salah ketik (\"ok\", \"mantep\") dan menyebut kelebihan aplikasi"},
    {"key": "question", "definition": "Bertanya, berharap, memberi saran, atau minta tambahan tayangan, paket, atau fitur, tanpa keluhan", "means": "neutral"},
    {"key": "mixed", "definition": "Memuji, tetapi juga menyebut kekurangan, masalah, atau permintaan perbaikan", "means": "neutral"},
    {"key": "none", "definition": "Tidak ada pendapat tentang aplikasi, misalnya hanya nama, salam, atau huruf acak", "means": "neutral"},
]
# Made up for this, so none of them is a review the labels are tested on (except "mantul", a common word).
TOPIC_EXAMPLES = [
    ("aplikasi ga jelas", "other"),
    ("mantul", "other"),
    ("hdjsk jdhs kks", "unclear"),
    ("nyedot kuota", "feature"),
    ("kok ga bisa download ke galeri", "feature"),
    ("udah langganan masih ada iklan", "ads"),
    ("suka banget drakornya", "content"),
    ("channel trans7 kok hilang", "content"),
    ("bisa nonton f1 ga di sini?", "content"),
    ("semoga ada liga jepang", "content"),
    ("di android tv saya aplikasinya ga muncul", "tv_casting"),
    ("habis update malah ga bisa dibuka", "crash"),
    ("error terus", "crash"),
    ("lagi seru nonton malah muter2 terus", "playback"),
    ("bikin gratis dong semua sinetronnya", "subscription"),
    ("masa nonton bola aja disuruh bayar", "subscription"),
    ("gimana cara beli paketnya?", "payment"),
    ("refund uang saya dong", "payment"),
    ("mau langganan tapi pembayarannya error", "payment"),
    ("udah beli paket sebulan kok liga inggris tetap ga bisa ditonton", "payment"),
    ("nomor hp saya ga bisa dipakai daftar", "login"),
]
SENTIMENT_EXAMPLES = [
    ("budi santoso", "none"),
    ("hdjsk jdhs kks", "none"),
    ("baru coba, nanti kalau bagus saya tambah bintangnya", "question"),
    ("ini gratis atau bayar?", "question"),
    ("semoga nanti ada liga jepang 😞", "question"),
    ("tolong tambah film korea ya min!!", "question"),
    ("tolong iklannya jgn lama2", "negative"),
    ("gajelas", "negative"),
    ("masa nonton bola aja disuruh bayar", "negative"),
    ("untung bgt ya, bayar langganan dapet bonus iklan 😂", "negative"),
    ("maaf mau tanya, kenapa udah bayar tapi blm bisa nonton?", "negative"),
    ("keren sih, tapi nonton bola harus bayar 😭", "mixed"),
    ("aplikasinya keren, cuma iklannya tolong dikurangi", "mixed"),
    ("saya suka tapi sering macet", "mixed"),
    ("filmnya lengkap, cocok buat keluarga", "positive"),
    ("bisa nonton siaran ulang bola", "positive"),
    ("oke lah", "positive"),
    ("mantebb jiwa", "positive"),
]
# With the topic that was already chosen. Without these, missing TV channels also counted as "TV & casting".
EXTRA_EXAMPLES = [
    ("siaran rcti diacak terus", "content", "none"),
    ("tambahin channel tv dong", "content", "none"),
    ("iklannya banyak, nontonnya juga sering macet", "ads", "playback"),
    ("udah bayar tapi ga bisa dipakai di smart tv", "payment", "tv_casting"),
    ("filmnya ga bisa diputar, error terus", "playback", "none"),
    ("adain paket liga inggris dong", "subscription", "none"),
    ("lag banget", "playback", "none"),
    ("aplikasinya ga kebuka di tv samsung", "tv_casting", "none"),
    ("harganya naik terus, film barunya juga dikit", "subscription", "content"),
    ("aplikasinya eror mulu, ga bisa nonton", "crash", "none"),
    ("iklannya panjang banget, langganannya mahal lagi", "ads", "subscription"),
    ("otp ga masuk, eh saldo malah kepotong", "login", "payment"),
]
# What exactly is wrong, asked only about negative reviews. The choices depend on the topic.
DETAILS = json.loads((HERE / "details.json").read_text(encoding="utf-8"))
ELSE = {"key": "else", "definition": "Keluhan lain, misalnya tentang unduhan, kuota, layar penuh, atau gangguan yang tidak dijelaskan"}
NONE = {"key": "none", "definition": "Tidak ada topik lain yang disebut dengan jelas"}
# The order matters a little, so this is the one that did best in the test.
TOPIC_CHOICES = [*TOPICS[5:8], *UNNAMED_TOPICS, TOPICS[8], *TOPICS[:5]]
QUESTIONS = {
    "topic": ("Pilih SATU topik yang menjadi masalah atau pesan utama ulasan ini.", TOPIC_CHOICES, TOPIC_EXAMPLES),
    "sentiment": ("Pilih sentimen ulasan ini berdasarkan isi teksnya.", SENTIMENTS, SENTIMENT_EXAMPLES),
    "extra": (
        "Topik utama ulasan ini sudah dipilih. Pilih satu topik LAIN yang juga disebut dengan jelas "
        "dalam ulasan, atau pilih bahwa tidak ada topik lain.",
        [*TOPICS, NONE],
        [(text, answer, chosen) for text, chosen, answer in EXTRA_EXAMPLES],
    ),
} | {
    f"detail:{t['key']}": (
        f"Ulasan ini mengeluh tentang {t['label']}. Pilih SATU keluhan yang paling sesuai dengan isi ulasan.",
        [*DETAILS[t["key"]]["choices"], ELSE],
        DETAILS[t["key"]]["examples"],
    )
    for t in TOPICS
}
KINDS = ("topic", "sentiment", "extra", "detail")  # each keeps its own slots, so its instructions stay cached

SINCE = "2022-12-31 17:00"  # UTC, so midnight on 1 January 2023 in Jakarta
MAX_EXTRA = 2  # topics besides the main one
MIN_EXTRA_CONF = 0.8  # below this, extra topics are often wrong
# Defined as opposites (paid but it doesn't work, or unhappy about paying), so
# tagging both is nearly always a mistake.
OPPOSITE = {"payment": "subscription", "subscription": "payment"}
CONTEXT = 1536  # tokens per slot
LABEL_COLUMNS = [
    "review_id", "content_hash", "labeler", "topic", "topic_conf", "sentiment", "sentiment_conf",
    "topic2", "topic2_conf", "topic3", "topic3_conf", "detail", "detail_conf",
]  # fmt: skip


def build_prompt(question: str, review: str, chosen: tuple[str, ...] = ()) -> str:
    """The review comes last so everything before it is computed only once."""
    ask, options, examples = QUESTIONS[question]
    letters = dict(zip((o["key"] for o in options), string.ascii_uppercase))
    choices = "\n".join(
        f"{letter}. {o['definition'] if question.startswith('detail') else o.get('label', o['key']) + ': ' + o['definition']}"
        for letter, o in zip(string.ascii_uppercase, options)
    )
    names = {t["key"]: t["label"] for t in TOPICS}
    shown = "\n".join(
        f'"{text}"' + "".join(f" (sudah dipilih: {names[c]})" for c in before) + f" -> {letters[answer]}"
        for text, answer, *before in examples
    )
    choices += f"\n\nContoh:\n{shown}" if examples else ""
    listed = ", ".join(t["label"] for t in TOPICS if t["key"] in chosen)
    already = f"\n\nTopik yang sudah dipilih: {listed}" if chosen else ""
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
    """Best answer and its share of the probability among the valid letters.

    Options that `mean` the same count together.
    """
    probs = {t["token"]: math.exp(t["logprob"]) for t in top_logprobs}
    shares: dict[str, float] = {}
    for letter, option in zip(string.ascii_uppercase, QUESTIONS[question][1]):
        if option["key"] not in exclude and letter in probs:
            answer = option.get("means", option["key"])
            shares[answer] = shares.get(answer, 0.0) + probs[letter]
    if not shares:
        raise ValueError(f"no valid answer among {[t['token'] for t in top_logprobs[:5]]}")
    best = max(shares, key=shares.get)
    return best, round(shares[best] / sum(shares.values()), 4)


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
        self.workers = 1 if self.build == "cpu" else 4
        self.port = port
        self.context = context
        self.slots = slots or self.workers * len(KINDS)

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
            "id_slot": KINDS.index(question.split(":")[0]) * self.workers + worker,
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
        detail = self._ask(f"detail:{topic[0]}", review, worker) if sentiment[0] == "negative" else (None, None)
        return (*topic, *sentiment, *(value for extra in extras for value in extra), *detail)

    def label(self, reviews: pd.DataFrame) -> pd.DataFrame:
        """Label a frame with `review_id` and `content`. The same text is only read once."""
        texts = list(dict.fromkeys(reviews["content"]))

        def run(worker: int) -> list[tuple]:
            return [(text, self._label_one(text, worker)) for text in texts[worker :: self.workers]]

        with ThreadPoolExecutor(self.workers) as pool:
            found = dict(row for part in pool.map(run, range(self.workers)) for row in part)
        rows = [(i, content_hash(text), LABELER, *found[text]) for i, text in zip(reviews["review_id"], reviews["content"])]
        return pd.DataFrame(rows, columns=LABEL_COLUMNS)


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
