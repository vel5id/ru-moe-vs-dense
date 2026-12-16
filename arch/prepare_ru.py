"""
Данные для сравнения архитектур: русская Википедия (danasone/wikipedia_ru), наш 32k BPE,
плюс синтетические биографии (synth_facts.py), каждая ровно K раз.

train.bin — ровно TRAIN_TOKENS токенов (документы перемешаны); обучение читает его
ОДИН раз последовательно (train_arch.py), так что каждая биография видна ровно K раз.
val.bin   — отложенные документы Википедии без биографий.

Запуск из nanoGPT/:  .venv/bin/python arch/prepare_ru.py
"""
import argparse
import json
import os
import random
import sys

import numpy as np
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from synth_facts import make_people, render_bio  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "data", "pretrain", "danasone_wikipedia_ru.txt")
OUT = os.path.join(HERE, "..", "data", "arch_ru")
TRAIN_TOKENS = 400_000_000
VAL_TOKENS = 5_000_000
SOFT_DOC_CHARS = 6000


def iter_documents(path):
    """Как в tokenize_data.py: абзацы копятся до ~6000 символов; 2+ пустые строки — граница."""
    buf, n, blank = [], 0, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip("\n")
            if not s.strip():
                blank += 1
                if blank >= 2 and buf:
                    yield "\n".join(buf)
                    buf, n = [], 0
                continue
            if blank == 1 and buf:
                buf.append("")
            blank = 0
            buf.append(s)
            n += len(s) + 1
            if n >= SOFT_DOC_CHARS:
                yield "\n".join(buf)
                buf, n = [], 0
    if buf:
        yield "\n".join(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer", "tokenizer.json"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    tok = Tokenizer.from_file(a.tokenizer)
    eos = tok.token_to_id("<|endoftext|>")
    docs, total, batch = [], 0, []

    def flush():
        nonlocal total
        for e in tok.encode_batch(batch, add_special_tokens=False):
            a = np.array(e.ids + [eos], dtype=np.uint16)
            docs.append(a)
            total += len(a)
        batch.clear()

    for d in iter_documents(SRC):
        batch.append(d)
        if len(batch) >= 10000:
            flush()
            print(f"\r{total / 1e6:.0f}M токенов", end="", flush=True)
    flush()
    print(f"\nВикипедия ru: {len(docs):,} документов, {total:,} токенов")

    rnd = random.Random(42)
    rnd.shuffle(docs)
    val, acc = [], 0
    while acc < VAL_TOKENS:
        val.append(docs.pop())
        acc += len(val[-1])

    people = make_people()
    bios = []
    for p in people:
        for _ in range(p["k"]):
            bios.append(np.array(tok.encode(render_bio(p, rnd)).ids + [eos], dtype=np.uint16))
    bio_tokens = sum(len(b) for b in bios)

    # Википедии берём столько, чтобы вместе с биографиями вышло ровно TRAIN_TOKENS
    wiki, acc = [], 0
    while acc < TRAIN_TOKENS - bio_tokens:
        wiki.append(docs.pop())
        acc += len(wiki[-1])
    train = wiki + bios
    rnd.shuffle(train)
    train = np.concatenate(train)  # без обрезки: иначе можно отрезать хвостовую биографию
    train.tofile(os.path.join(out, "train.bin"))
    np.concatenate(val).tofile(os.path.join(out, "val.bin"))
    json.dump(people, open(os.path.join(out, "people.json"), "w"), ensure_ascii=False)
    stats = {"wiki_docs_total": len(docs) + len(wiki) + len(val), "train_tokens": int(len(train)),
             "val_tokens": int(sum(len(v) for v in val)), "bio_count": len(bios),
             "bio_tokens": int(bio_tokens), "wiki_tokens_in_train": int(len(train) - bio_tokens)}
    json.dump(stats, open(os.path.join(out, "stats.json"), "w"), indent=1)
    print(stats)


if __name__ == "__main__":
    main()
