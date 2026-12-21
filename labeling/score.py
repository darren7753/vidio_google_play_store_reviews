"""Label reviews with an instruction-tuned model by comparing answer letters.

Each question is one forward pass: we read the probabilities of the letters
A, B, C... as the next token. Nothing is generated, so there is nothing to
parse, results are repeatable, and every label comes with a confidence.
"""

import string

import torch

SENTIMENTS = [
    {"key": "positive", "definition": "Penulis puas atau memuji"},
    {"key": "neutral", "definition": "Pertanyaan, saran, atau campuran pujian dan keluhan yang seimbang"},
    {"key": "negative", "definition": "Penulis kecewa, marah, atau mengeluh"},
]
QUESTIONS = {
    "topic": "Pilih SATU topik yang menjadi masalah atau pesan utama ulasan ini.",
    "sentiment": "Pilih sentimen ulasan ini berdasarkan isi teksnya.",
}


def build_prompt(tokenizer, question: str, options: list[dict], review: str) -> str:
    choices = "\n".join(
        f"{letter}. {o.get('label', o['key'])}: {o['definition']}"
        for letter, o in zip(string.ascii_uppercase, options)
    )
    message = (
        "Berikut ulasan pengguna aplikasi streaming Vidio di Google Play Store.\n\n"
        f'Ulasan: """{review}"""\n\n{QUESTIONS[question]}\n\n{choices}\n\n'
        "Jawab hanya dengan satu huruf."
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True
    )


def answer_ids(tokenizer, count: int) -> list[int]:
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in string.ascii_uppercase[:count]]
    assert all(len(i) == 1 for i in ids), "answer letters must be single tokens"
    return [i[0] for i in ids]


@torch.inference_mode()
def classify(model, tokenizer, question: str, options: list[dict], reviews: list[str]):
    """Return (key, confidence) for each review."""
    prompts = [build_prompt(tokenizer, question, options, r) for r in reviews]
    # Padding goes on the left so the last position is always the answer. The
    # chat template already contains the start token.
    batch = tokenizer(
        prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
    ).to(model.device)
    logits = model(**batch, logits_to_keep=1).logits[:, -1].float()
    logits = logits[:, answer_ids(tokenizer, len(options))]
    if not torch.isfinite(logits).all():
        raise FloatingPointError("model returned NaN or infinity")
    confidence, index = logits.softmax(-1).max(-1)
    return [(options[i]["key"], round(c, 4)) for i, c in zip(index.tolist(), confidence.tolist())]
