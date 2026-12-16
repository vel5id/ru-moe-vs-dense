"""
SFT-данные v2 для русских моделей: больше коротких ответов, без рассуждений <think>, без утечек тестовых фактов.

Отличия от arch/prepare_sft_ru.py (v1 давал медиану ответа ~394 токена, и модель на фактический вопрос
начинала издалека и не называла факт):
  * d0rj/alpaca-cleaned-ru — целиком (ответы короче);
  * t-tech/T-Wix — только subset=general (без reasoning/<think>, english_corpus, long_context);
    все примеры, где самый длинный ответ ≤ --short_max токенов, и не больше --long_cap примеров
    с ответами до --long_max токенов; длиннее — отброшены;
  * примеры, похожие на тестовые 500 фактов (arch/facts_ru_500.jsonl), выкинуты: вопрос теста целиком
    в реплике пользователя или начало фразы теста («Столица Франции») вместе с ответом в тексте.
Формат и упаковка те же, что в v1 (chat_format.encode_chat, строки по 1024, labels = -1 вне ответа).

Запуск из nanoGPT/:  .venv/bin/python arch/prepare_sft_ru_v2.py
"""
import argparse
import json
import os
import random
import re
import sys

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
NANO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, NANO)
sys.path.insert(0, HERE)
from chat_format import IGNORE_INDEX, PAD_TOKEN, encode_chat  # noqa: E402
from prepare_sft_ru import BLOCK, SEED, VAL_FRACTION, alpaca, pack, twix  # noqa: E402


def norm(s):
    return re.sub(r"\s+", " ", s.lower().replace("ё", "е")).strip()


def leak_keys(path):
    keys = []
    for line in open(path, encoding="utf-8"):
        f = json.loads(line)
        q = norm(f["q"]).rstrip("?").strip()
        stem = norm(f["cloze"]).rstrip("—-– ").strip()
        keys.append((q, stem, [norm(a).split("|")[0] for a in f["ans"] if a.strip("|")]))
    return keys


def leaks(msgs, keys):
    user = norm(" ".join(m["content"] for m in msgs if m["role"] == "user"))
    text = norm(" ".join(m["content"] for m in msgs))
    for q, stem, ans in keys:
        if q in user or (stem in text and any(a in text for a in ans)):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(NANO, "data", "instruction_ru_v2"))
    ap.add_argument("--tokenizer", default=os.path.join(NANO, "tokenizer_ru", "tokenizer.json"))
    ap.add_argument("--facts", default=os.path.join(HERE, "facts_ru_500.jsonl"))
    ap.add_argument("--short_max", type=int, default=300)
    ap.add_argument("--long_max", type=int, default=700)
    ap.add_argument("--long_cap", type=int, default=15000)
    ap.add_argument("--extra_qa", default="", help="jsonl {q, a} (arch/gen_qa_deepseek.py) → добавить источником deepseek_qa (SFT v3)")
    ap.add_argument("--extra_qa_repeat", type=int, default=1, help="сколько раз повторить пары --extra_qa в train (val — без повторов)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = Tokenizer.from_file(a.tokenizer)
    pad = tok.token_to_id(PAD_TOKEN)
    keys = leak_keys(a.facts)
    random.seed(SEED)
    train, val, stats = [], [], {}

    def add(name, items, normf, subset=None):
        st = {"kept_short": 0, "kept_long": 0, "too_long": 0, "think": 0, "leak": 0, "bad": 0, "other_subset": 0}
        exs, n_long = [], 0
        for item in items:
            if subset and item.get("subset") != subset:
                st["other_subset"] += 1
                continue
            msgs = normf(item)
            if len(msgs) < 2 or msgs[0]["role"] != "user" or not any(m["role"] == "assistant" for m in msgs):
                st["bad"] += 1
                continue
            if any("<think>" in m["content"] for m in msgs):
                st["think"] += 1
                continue
            amax = max(len(tok.encode(m["content"]).ids) for m in msgs if m["role"] == "assistant")
            if amax > a.long_max or (amax > a.short_max and n_long >= a.long_cap):
                st["too_long"] += 1
                continue
            if leaks(msgs, keys):
                st["leak"] += 1
                continue
            ids, lab = encode_chat(tok, msgs)
            if len(ids) > BLOCK:
                st["too_long"] += 1
                continue
            if amax > a.short_max:
                n_long += 1
                st["kept_long"] += 1
            else:
                st["kept_short"] += 1
            exs.append((np.array(ids, np.int16), np.array(lab, np.int16)))
        random.shuffle(exs)
        n_val = max(1, int(len(exs) * VAL_FRACTION))
        val.extend(exs[:n_val])
        train.extend(exs[n_val:])
        stats[name] = st
        print(name, st, flush=True)

    add("d0rj/alpaca-cleaned-ru", load_dataset("d0rj/alpaca-cleaned-ru", split="train").shuffle(seed=SEED), alpaca)
    add("t-tech/T-Wix", load_dataset("t-tech/T-Wix", split="train").shuffle(seed=SEED), twix, subset="general")
    if a.extra_qa:
        seen, qa = set(), []
        for line in open(a.extra_qa, encoding="utf-8"):
            r = json.loads(line)
            if norm(r["q"]) not in seen:
                seen.add(norm(r["q"]))
                qa.append(r)
        n_tr = len(train)
        add("deepseek_qa", qa, lambda r: [{"role": "user", "content": r["q"]}, {"role": "assistant", "content": r["a"]}])
        train.extend(train[n_tr:] * (a.extra_qa_repeat - 1))
    random.shuffle(train)
    meta = {"block_size": BLOCK, "pad_id": pad, "sources": stats, "tokenizer": os.path.abspath(a.tokenizer),
            "short_max": a.short_max, "long_max": a.long_max, "long_cap": a.long_cap}
    for split, exs in (("train", train), ("val", val)):
        ids, lab = pack(exs, pad)
        ids.tofile(os.path.join(a.out, f"{split}_input_ids.bin"))
        lab.tofile(os.path.join(a.out, f"{split}_labels.bin"))
        meta[f"{split}_rows"], meta[f"{split}_examples"] = len(ids), len(exs)
        meta[f"{split}_supervised_tokens"] = int((lab != IGNORE_INDEX).sum())
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
