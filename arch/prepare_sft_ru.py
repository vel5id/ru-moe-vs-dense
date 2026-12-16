"""
Инструктивные данные для русских моделей (E-110M, MoE-110M): токенайзер tokenizer_ru, только русские источники.

Формат тот же, что у data/instruction/prepare.py (единый чат-шаблон chat_format.encode_chat, упаковка целыми
примерами в строки по 1024, loss только по ответу и завершающему <|endoftext|>):
  train_input_ids.bin / train_labels.bin / val_input_ids.bin / val_labels.bin — int16, labels = -1 вне ответа.

Запуск из nanoGPT/:  .venv/bin/python arch/prepare_sft_ru.py
"""
import argparse
import json
import os
import random
import sys

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
NANO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, NANO)
from chat_format import IGNORE_INDEX, PAD_TOKEN, encode_chat  # noqa: E402

BLOCK, SEED, VAL_FRACTION = 1024, 42, 0.02


def twix(ex):
    return [{"role": m["role"], "content": (m.get("content") or "").strip()} for m in ex.get("messages", [])
            if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()]


def alpaca(ex):
    instr, inp, out = ((ex.get(k) or "").strip() for k in ("instruction", "input", "output"))
    if inp:
        instr = f"{instr}\n\n{inp}"
    return [{"role": "user", "content": instr}, {"role": "assistant", "content": out}] if instr and out else []


SOURCES = {"t-tech/T-Wix": (twix, 90000), "d0rj/alpaca-cleaned-ru": (alpaca, 60000)}


def pack(exs, pad):
    rows_i, rows_l = [], []
    ci, cl, pos = np.full(BLOCK, pad, np.int16), np.full(BLOCK, IGNORE_INDEX, np.int16), 0
    for ids, lab in exs:
        if pos + len(ids) > BLOCK:
            rows_i.append(ci)
            rows_l.append(cl)
            ci, cl, pos = np.full(BLOCK, pad, np.int16), np.full(BLOCK, IGNORE_INDEX, np.int16), 0
        ci[pos:pos + len(ids)], cl[pos:pos + len(ids)] = ids, lab
        pos += len(ids)
    if pos:
        rows_i.append(ci)
        rows_l.append(cl)
    return np.stack(rows_i), np.stack(rows_l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(NANO, "data", "instruction_ru"))
    ap.add_argument("--tokenizer", default=os.path.join(NANO, "tokenizer_ru", "tokenizer.json"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = Tokenizer.from_file(a.tokenizer)
    pad = tok.token_to_id(PAD_TOKEN)
    random.seed(SEED)
    train, val, stats = [], [], {}
    for name, (norm, cap) in SOURCES.items():
        st = {"kept": 0, "long": 0, "bad": 0}
        exs = []
        for item in load_dataset(name, split="train").shuffle(seed=SEED):
            if st["kept"] >= cap:
                break
            msgs = norm(item)
            if len(msgs) < 2 or msgs[0]["role"] != "user" or not any(m["role"] == "assistant" for m in msgs):
                st["bad"] += 1
                continue
            ids, lab = encode_chat(tok, msgs)
            if len(ids) > BLOCK:
                st["long"] += 1
                continue
            exs.append((np.array(ids, np.int16), np.array(lab, np.int16)))
            st["kept"] += 1
        random.shuffle(exs)
        n_val = max(1, int(len(exs) * VAL_FRACTION))
        val += exs[:n_val]
        train += exs[n_val:]
        stats[name] = st
        print(name, st, flush=True)
    random.shuffle(train)
    meta = {"block_size": BLOCK, "pad_id": pad, "sources": stats, "tokenizer": os.path.abspath(a.tokenizer)}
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
