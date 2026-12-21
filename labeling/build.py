"""Pick the reviews to label and build the self-contained Colab/Kaggle notebook.

    uv run python -m labeling.build
"""

import base64
import gzip
import json
from pathlib import Path

import duckdb
import pandas as pd

from vidio_reviews.store import DATA_DIR

HERE = Path(__file__).resolve().parent
GOLD_SIZE = 300
# Mostly recent complaints, because that is what the daily model will see, plus
# older and positive reviews so it also learns those.
STRATA = [  # (from 2023 on, 3 stars or fewer, how many)
    (True, True, 2650),
    (False, True, 1325),
    (True, False, 795),
    (False, False, 530),
]


def sample() -> pd.DataFrame:
    """Same reviews every time: ordered by a hash instead of drawn at random."""
    parts = [
        duckdb.execute(
            r"""
            select review_id, content from (
                select *, row_number() over (partition by lower(trim(content)) order by review_id) copy
                from read_parquet(?)
                where len(string_split_regex(trim(content), '\s+')) >= 3
                  and created_at < '2026-12-20'
            )
            where copy = 1 and (created_at >= '2023-01-01') = ? and (score <= 3) = ?
            order by md5(review_id) limit ?
            """,
            [str(DATA_DIR / "reviews/*.parquet"), *stratum],
        ).df()
        for stratum in STRATA
    ]
    return pd.concat(parts).sample(frac=1, random_state=7).reset_index(drop=True)


def cell(kind: str, source: str) -> dict:
    out = {"cell_type": kind, "metadata": {}, "source": source.strip().splitlines(keepends=True)}
    return out | ({"outputs": [], "execution_count": None} if kind == "code" else {})


INTRO = """
# Label Vidio reviews with Sahabat-AI

**Colab:** Runtime → Change runtime type → **T4 GPU**, then Runtime → **Run all**. Keep the tab open.
**Kaggle:** Settings → Accelerator → **GPU T4 x2** and Internet **on**, then Run All.

The reviews are already inside this notebook (text only, no names). At the end it downloads
`sahabat_labels.csv`; put that file in the project's `labeling/` folder.

If it stops halfway, run all cells again: it continues from the last save as long as the session is alive.
"""

INSTALL = "%pip install -q transformers==5.27.1 accelerate==1.16.0 bitsandbytes==0.51.0"

LOAD = """
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct"

def load_model(dtype):
    assert torch.cuda.is_available(), "No GPU: choose T4 GPU in the runtime settings, then run again"
    return AutoModelForCausalLM.from_pretrained(
        MODEL,
        device_map={"": 0},
        dtype=dtype,
        attn_implementation="eager",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        ),
    ).eval()

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = load_model(torch.float16)
"""

CHECK = """
import gc

EXAMPLES = [
    ("kode otp tidak pernah masuk, jadi tidak bisa login", "login", "negative"),
    ("sudah bayar pakai dana tapi paket belum aktif, uang saya hilang", "payment", "negative"),
    ("iklannya kebanyakan, tiap 5 menit muncul iklan", "ads", "negative"),
    ("nonton bola buffering terus padahal wifi kencang", "playback", "negative"),
    ("aplikasi keluar sendiri terus setelah diupdate", "crash", "negative"),
    ("aplikasinya bagus sekali, mantap, sukses terus", "other", "positive"),
]
texts = [e[0] for e in EXAMPLES]

def try_examples():
    return (classify(model, tokenizer, "topic", TOPICS, texts),
            classify(model, tokenizer, "sentiment", SENTIMENTS, texts))

try:
    topics, sentiments = try_examples()
except FloatingPointError:
    print("float16 is not stable here, reloading with bfloat16 (slower)")
    del model; gc.collect(); torch.cuda.empty_cache()
    model = load_model(torch.bfloat16)
    topics, sentiments = try_examples()

for (text, want_t, want_s), t, s in zip(EXAMPLES, topics, sentiments):
    print("OK " if (t[0], s[0]) == (want_t, want_s) else "?? ", t, s, "|", text)
right = sum(t[0] == e[1] for e, t in zip(EXAMPLES, topics))
print(f"{right}/6 topics as expected" + ("" if right >= 4 else ". That is low: stop here and check before the full run"))
"""

RUN = """
import time
from pathlib import Path

OUT = Path("sahabat_labels.csv")
BATCH = 16
rows = pd.read_csv(OUT).to_dict("records") if OUT.exists() else []
done = {r["review_id"] for r in rows}
todo = reviews[~reviews.review_id.isin(done)]
print(f"{len(done)} done, {len(todo)} to go")

start = time.time()
for i in range(0, len(todo), BATCH):
    part = todo.iloc[i : i + BATCH]
    texts = part.content.tolist()
    topic = classify(model, tokenizer, "topic", TOPICS, texts)
    sentiment = classify(model, tokenizer, "sentiment", SENTIMENTS, texts)
    rows += [
        {"review_id": r, "topic": t[0], "topic_conf": t[1], "sentiment": s[0], "sentiment_conf": s[1]}
        for r, t, s in zip(part.review_id, topic, sentiment)
    ]
    finished = i + len(part)
    if (i // BATCH) % 10 == 0 or finished == len(todo):
        pd.DataFrame(rows).to_csv(OUT, index=False)
        left = (time.time() - start) / finished * (len(todo) - finished) / 60
        print(f"{finished}/{len(todo)}, about {left:.0f} min left")
"""

FINISH = """
labels = pd.read_csv(OUT)
assert set(labels.review_id) == set(reviews.review_id), "not finished: run the previous cell again"
display(labels.topic.value_counts(), labels.sentiment.value_counts())
print("median topic confidence:", labels.topic_conf.median())
try:
    from google.colab import files
    files.download(str(OUT))
except ImportError:
    print("Kaggle: download sahabat_labels.csv from the Output panel on the right")
"""


def notebook(reviews: pd.DataFrame) -> dict:
    packed = base64.b85encode(gzip.compress(reviews.to_csv(index=False).encode(), mtime=0)).decode()
    topics = json.loads((HERE / "topics.json").read_text())
    data = (
        "import base64, gzip, io\nimport pandas as pd\n\n"
        f"TOPICS = {json.dumps(topics, ensure_ascii=False, indent=1)}\n"
        f"PACKED = {packed!r}\n"
        "reviews = pd.read_csv(io.BytesIO(gzip.decompress(base64.b85decode(PACKED))), keep_default_na=False)\n"
        "print(len(reviews), 'reviews')"
    )
    code = [INSTALL, data, (HERE / "score.py").read_text(), LOAD, CHECK, RUN, FINISH]
    return {
        "cells": [cell("markdown", INTRO), *(cell("code", c) for c in code)],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> None:
    reviews = sample()
    # The hand-labeled reviews go first, so the model can be judged early.
    reviews.head(GOLD_SIZE).to_csv(HERE / "gold_reviews.csv", index=False)
    path = HERE / "sahabat_ai_labeling.ipynb"
    path.write_text(json.dumps(notebook(reviews), ensure_ascii=False, indent=1) + "\n")
    print(f"{len(reviews)} reviews, {GOLD_SIZE} to label by hand, notebook {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
