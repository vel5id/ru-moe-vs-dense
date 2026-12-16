"""
Оценка модели на наборе из 500 фактов (arch/facts_ru_500.jsonl, собирается arch/facts_ru.py).

--mode=cloze  модель без дообучения продолжает начало фразы (жадно, 12 токенов);
--mode=chat   чат-модель после arch/sft_ru110.py отвечает на вопрос (жадно, до 200 токенов).
Лимит меняется через --max_new_tokens (обучающие ответы SFT длинные: медиана ~400 токенов).
Ответ засчитывается по facts_ru.is_correct (целое слово / начало слова / число целиком).
Пишет json: записи по каждому факту и точность по категориям.

Запуск из nanoGPT/:  .venv/bin/python arch/eval_facts.py --ckpt=arch/runs/ru110/model.pt --mode=cloze --out=arch/runs/ru110/facts500.json
"""
import argparse
import json
import os
import sys

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
NANO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, NANO)
from arch_adapter import CachedLM, generate_batch, load_arch  # noqa: E402
from chat_format import EOS_TOKEN, USER_TOKEN, build_inference_prompt_ids  # noqa: E402
from facts_ru import is_correct, load_facts  # noqa: E402


@torch.no_grad()
def greedy(m, ids, stop, n, dev, use_cache="graph"):
    out = []
    lm = CachedLM(m, ids, n, dev, use_cache)
    for _ in range(n):
        nx = int(lm.next().argmax())
        if nx in stop:
            return out, True
        out.append(nx)
        lm.push(nx)
    return out, False


def greedy_many(m, prompts, stop, n, dev, batch=64):
    """Жадные ответы на список промптов: batch > 0 — батчами на GPU (generate_batch), 0 — по одному (greedy)."""
    if batch > 0 and str(dev).startswith("cuda"):
        return generate_batch(m, prompts, stop, n, greedy=True, batch=batch)
    return [greedy(m, p, stop, n, dev) for p in prompts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", required=True, choices=["cloze", "chat"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--facts", default=os.path.join(HERE, "facts_ru_500.jsonl"))
    ap.add_argument("--tokenizer", default=os.path.join(NANO, "tokenizer_ru", "tokenizer.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_new_tokens", type=int, default=None, help="по умолчанию: cloze 12, chat 200")
    ap.add_argument("--batch", type=int, default=64, help="строк генерации за раз на GPU; 0 — по одной, как раньше")
    a = ap.parse_args()
    facts = load_facts(a.facts)
    n_new = a.max_new_tokens or (200 if a.mode == "chat" else 12)
    m, tok = load_arch(a.ckpt, a.device), Tokenizer.from_file(a.tokenizer)
    eos = tok.token_to_id(EOS_TOKEN)
    if a.mode == "chat":
        prompts = [f["q"] for f in facts]
        ids = [build_inference_prompt_ids(tok, [{"role": "user", "content": q}]) for q in prompts]
        stop = {eos, tok.token_to_id(USER_TOKEN)}
    else:
        prompts = [f["cloze"] for f in facts]
        ids, stop = [tok.encode(q).ids for q in prompts], {eos}
    rows = []
    for f, prompt, (out, stopped) in zip(facts, prompts, greedy_many(m, ids, stop, n_new, a.device, a.batch)):
        text = tok.decode(out).strip()
        rows.append({"cat": f["cat"], "prompt": prompt, "ans": f["ans"], "out": text, "eos": stopped, "tokens": len(out),
                     "ok": is_correct(text, f["ans"])})
    cats = {}
    for r in rows:
        c = cats.setdefault(r["cat"], [0, 0])
        c[0] += r["ok"]
        c[1] += 1
    res = {"ckpt": a.ckpt, "mode": a.mode, "facts_file": a.facts, "max_new_tokens": n_new, "ok": sum(r["ok"] for r in rows), "total": len(rows),
           "by_cat": {k: {"ok": v[0], "total": v[1]} for k, v in cats.items()}, "rows": rows}
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("ckpt", "mode", "ok", "total", "by_cat")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
