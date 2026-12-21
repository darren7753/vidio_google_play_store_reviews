"""Build the self-contained notebook that labels every review still waiting.

    uv run python -m labeling.build

After importing partial results, run this again to get a notebook with only the
reviews that are left.
"""

import base64
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from vidio_reviews import label, store

HERE = Path(__file__).resolve().parent
GOLD = HERE / "gold_reviews.csv"
GOLD_SIZE = 300

INTRO = """
# Label Vidio reviews with Sahabat-AI

In Colab: Runtime → Change runtime type → **T4 GPU**, then Runtime → **Run all**. Keep the tab open.

The reviews are already inside this notebook (text only, no names). It saves to `sahabat_labels.csv`
as it goes and downloads that file at the end. If it stops early, run all cells again to continue.
If the session is about to end, download the file from the Files panel: partial results are useful too.
"""

CHECK = """
import shutil
from vidio_reviews import label

assert shutil.which("nvidia-smi"), "No GPU: choose T4 GPU in the runtime settings, then run again"
labeler = label.Labeler().__enter__()

EXAMPLES = {
    "kode otp tidak pernah masuk, jadi tidak bisa login": "login",
    "sudah bayar pakai dana tapi paket belum aktif": "payment",
    "iklannya kebanyakan, tiap 5 menit muncul iklan": "ads",
    "nonton bola buffering terus padahal wifi kencang": "playback",
    "aplikasi keluar sendiri terus setelah diupdate": "crash",
    "aplikasinya bagus sekali, mantap, sukses terus": "other",
}
result = labeler.label(pd.DataFrame({"review_id": list(EXAMPLES), "content": list(EXAMPLES)}))
right = result.topic == result.review_id.map(EXAMPLES)
display(result[["review_id", "topic", "topic_conf", "sentiment", "sentiment_conf"]])
print(f"{right.sum()}/6 topics as expected")
assert right.sum() >= 4, "Too many wrong answers: stop here and share this output"
"""

RUN = """
import time
from pathlib import Path

OUT = Path("sahabat_labels.csv")
CHUNK = 200
saved = [pd.read_csv(OUT)] if OUT.exists() else []
todo = reviews[~reviews.review_id.isin(saved[0].review_id)] if saved else reviews
print(f"{len(reviews) - len(todo)} done, {len(todo)} to go")

start = time.time()
for i in range(0, len(todo), CHUNK):
    saved.append(labeler.label(todo.iloc[i : i + CHUNK]))
    pd.concat(saved).to_csv(OUT, index=False)
    finished = min(i + CHUNK, len(todo))
    if (i // CHUNK) % 5 == 0 or finished == len(todo):
        pace = (time.time() - start) / finished
        print(f"{finished}/{len(todo)}, {pace:.2f}s per review, about {pace * (len(todo) - finished) / 60:.0f} min left")
"""

FINISH = """
labels = pd.read_csv(OUT)
assert set(labels.review_id) == set(reviews.review_id), "not finished: run the previous cell again"
labeler.__exit__()
display(labels.topic.value_counts(), labels.sentiment.value_counts())
try:
    from google.colab import files
    files.download(str(OUT))
except ImportError:
    print("Saved to", OUT.resolve())
"""


def pack(text: str) -> str:
    return base64.b85encode(gzip.compress(text.encode(), mtime=0)).decode()


def setup(reviews: pd.DataFrame) -> str:
    """A cell that recreates the project's labeling code and the reviews."""
    package = Path(label.__file__).parent
    files = {f"vidio_reviews/{n}": pack((package / n).read_text(encoding="utf-8")) for n in ("label.py", "topics.json")}
    return (
        "import base64, gzip, io, os\nimport pandas as pd\n\n"
        "unpack = lambda text: gzip.decompress(base64.b85decode(text)).decode()\n"
        "os.makedirs('vidio_reviews', exist_ok=True)\n"
        f"for name, text in {files!r}.items():\n"
        "    with open(name, 'w', encoding='utf-8') as f:\n        f.write(unpack(text))\n"
        f"reviews = pd.read_csv(io.StringIO(unpack({pack(reviews.to_csv(index=False))!r})), keep_default_na=False)\n"
        "print(len(reviews), 'reviews')"
    )


def cell(kind: str, source: str) -> dict:
    out = {"cell_type": kind, "metadata": {}, "source": source.strip().splitlines(keepends=True)}
    return out | ({"outputs": [], "execution_count": None} if kind == "code" else {})


def pick_gold(reviews: pd.DataFrame) -> pd.DataFrame:
    """A fixed random sample of distinct reviews; ordering by a hash keeps it repeatable."""
    order = reviews["review_id"].map(lambda i: hashlib.md5(i.encode()).hexdigest())
    text = reviews["content"].str.strip().str.lower()
    return reviews.assign(order=order, text=text).sort_values("order").drop_duplicates("text").head(GOLD_SIZE)


def main() -> None:
    reviews = store.load_reviews()
    if not GOLD.exists():  # never replace a set that may already be labeled
        pick_gold(label.eligible(reviews))[["review_id", "content"]].to_csv(GOLD, index=False)
    gold = pd.read_csv(GOLD)["review_id"]

    todo = label.pending(reviews, store.load_labels())
    # Hand-labeled reviews go first, so accuracy can be checked early.
    todo = pd.concat([todo[todo["review_id"].isin(gold)], todo[~todo["review_id"].isin(gold)]])
    cells = [cell("markdown", INTRO)]
    cells += [cell("code", c) for c in (setup(todo[["review_id", "content"]]), CHECK, RUN, FINISH)]
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    path = HERE / "sahabat_ai_labeling.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(todo)} reviews to label, notebook {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
