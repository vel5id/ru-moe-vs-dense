"""
Данные для E-110M: только русский язык, новый ru-токенизатор.
Источники: ru Википедия (data/pretrain/danasone_wikipedia_ru.txt) + FineWeb-2 rus_Cyrl (parquet).
Пишем потоково, пока train не наберёт --train_tokens; документы, у которых hash(текста) % 400 == 0,
уходят в val (и их сырой текст — в val_docs.jsonl, чтобы базовую модель оценить на том же тексте в bpb).

Запуск из nanoGPT/:  .venv/bin/python arch/prepare_ru110.py
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prepare_ru import iter_documents  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, ".."))
WIKI = os.path.join(ROOT, "data", "pretrain", "danasone_wikipedia_ru.txt")
FW = os.path.join(ROOT, "data", "fineweb2_ru", "data", "rus_Cyrl", "train")


def fineweb_docs(labels="", drop=(), st=None):
    """labels — каталог из label_fineweb.py; документы из кластеров drop пропускаются."""
    for f in sorted(glob.glob(os.path.join(FW, "*.parquet"))):
        pf = pq.ParquetFile(f)
        lab = np.load(os.path.join(labels, os.path.basename(f).replace(".parquet", ".npy"))) if labels else None
        row = 0
        for rg in range(pf.num_row_groups):
            for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                row += 1
                if lab is not None:
                    if lab[row - 1] < 0:
                        raise SystemExit(f"{f}: строка {row - 1} не размечена")
                    if lab[row - 1] in drop:
                        st["dropped_docs"] += 1
                        continue
                yield t


def all_docs(labels="", drop=(), st=None):
    yield from (("wiki", d) for d in iter_documents(WIKI))
    yield from (("fineweb2", d) for d in fineweb_docs(labels, drop, st))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer_ru", "tokenizer.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "ru110"))
    ap.add_argument("--train_tokens", type=float, default=3.1e9)
    ap.add_argument("--labels", default="", help="каталог разметки кластерами (label_fineweb.py)")
    ap.add_argument("--drop", default="", help="номера кластеров через запятую, которые не берём")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = Tokenizer.from_file(a.tokenizer)
    eos = tok.token_to_id("<|endoftext|>")
    ftr = open(os.path.join(a.out, "train.bin"), "wb")
    fva = open(os.path.join(a.out, "val.bin"), "wb")
    fvd = open(os.path.join(a.out, "val_docs.jsonl"), "w", encoding="utf-8")
    st = {"train": {"wiki": 0, "fineweb2": 0}, "val": {"wiki": 0, "fineweb2": 0}, "val_docs": 0, "val_bytes": 0,
          "dropped_docs": 0, "fineweb_docs": 0}
    drop = frozenset(int(x) for x in a.drop.split(",") if x)
    batch = []

    def flush():
        enc = tok.encode_batch([d for _, d in batch], add_special_tokens=False)
        for (src, d), e in zip(batch, enc):
            arr = np.array(e.ids + [eos], dtype=np.uint16)
            if int(hashlib.md5(d.encode()).hexdigest(), 16) % 400 == 0:
                arr.tofile(fva)
                st["val"][src] += len(arr)
                st["val_docs"] += 1
                st["val_bytes"] += len(d.encode())
                fvd.write(json.dumps({"src": src, "text": d}, ensure_ascii=False) + "\n")
            else:
                arr.tofile(ftr)
                st["train"][src] += len(arr)
        batch.clear()

    for src, d in all_docs(a.labels, drop, st):
        if not d.strip():
            continue
        st["fineweb_docs"] += src == "fineweb2"
        batch.append((src, d))
        if len(batch) >= 20000:
            flush()
            n = sum(st["train"].values())
            print(f"\r{n / 1e6:,.0f}M train токенов  {st['train']}", end="", flush=True)
            if n >= a.train_tokens:
                break
    else:
        flush()
    for f in (ftr, fva, fvd):
        f.close()
    st["train_tokens"] = sum(st["train"].values())
    st["val_tokens"] = sum(st["val"].values())
    json.dump(st, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print("\n", st)


if __name__ == "__main__":
    main()
