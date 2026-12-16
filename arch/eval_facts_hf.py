"""
Те же 500 фактов (facts_ru_500.jsonl, проверка facts_ru.is_correct) для сторонних моделей Hugging Face — для сравнения с нашими.

--mode=cloze  базовая модель дополняет начало фразы (жадно, 12 токенов), как eval_facts.py --mode=cloze;
--mode=chat   чат-модель отвечает на вопрос в своём шаблоне чата (жадно, --max_new_tokens, по умолчанию 48, как merge_eval t48).
Пакетами с левым паддингом. По умолчанию CPU (GPU может быть занят игрой/обучением).

Запуск из nanoGPT/:  .venv/bin/python arch/eval_facts_hf.py --model=Qwen/Qwen2.5-0.5B-Instruct --mode=chat --out=arch/runs/hf_compare/qwen25_05b.json
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from facts_ru import is_correct, load_facts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", required=True, choices=["cloze", "chat"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--facts", default=os.path.join(HERE, "facts_ru_500.jsonl"))
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    n_new = a.max_new_tokens or (12 if a.mode == "cloze" else 48)
    facts = load_facts(a.facts)[: a.limit or None]
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = torch.float32 if a.device == "cpu" else torch.bfloat16
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt).to(a.device).eval()
    n_params = sum(p.numel() for p in m.parameters())

    def prompt(f):
        if a.mode == "cloze":
            return f["cloze"]
        kw = {"enable_thinking": False} if "qwen3" in a.model.lower() else {}
        return tok.apply_chat_template([{"role": "user", "content": f["q"]}], tokenize=False, add_generation_prompt=True, **kw)

    rows, t0 = [], time.time()
    for i in range(0, len(facts), a.batch):
        fs = facts[i:i + a.batch]
        enc = tok([prompt(f) for f in fs], return_tensors="pt", padding=True, add_special_tokens=a.mode == "cloze").to(a.device)
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=n_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for f, o in zip(fs, out[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(o, skip_special_tokens=True).strip()
            rows.append({"cat": f["cat"], "prompt": f["cloze"] if a.mode == "cloze" else f["q"], "ans": f["ans"], "out": text,
                         "ok": is_correct(text, f["ans"])})
        print(len(rows), sum(r["ok"] for r in rows), round((time.time() - t0) / 60, 1), "min", flush=True)
    cats = {}
    for r in rows:
        c = cats.setdefault(r["cat"], [0, 0])
        c[0] += r["ok"]
        c[1] += 1
    res = {"model": a.model, "params": n_params, "mode": a.mode, "max_new_tokens": n_new, "ok": sum(r["ok"] for r in rows),
           "total": len(rows), "by_cat": {k: {"ok": v[0], "total": v[1]} for k, v in cats.items()}, "rows": rows}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("model", "params", "mode", "ok", "total")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.exit(main())
