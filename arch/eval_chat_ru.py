"""
Оценка русской чат-модели (после arch/sft_ru110.py): 200 открытых вопросов (arch/chat_questions_ru.py,
10 категорий) + 36 вопросов с проверяемым ответом.

Метрики по открытым вопросам — как в scripts/eval_chat.py: stop_rate (ответ закончился <|endoftext|>),
avg_tokens, distinct2 (доля уникальных биграмм), ru_ok (ответ кириллицей). По фактам — доля ответов
(жадная генерация), где встречается одна из ожидаемых подстрок. Пишет markdown-отчёт и json рядом.

Лимиты: открытые вопросы 768 токенов, факты 200. Обучающие ответы SFT длинные (медиана ~400 токенов,
в 200 укладывается треть), поэтому при малом лимите stop_rate измеряет лимит, а не модель.

Запуск из nanoGPT/:  .venv/bin/python arch/eval_chat_ru.py --ckpt=arch/runs/ru110_sft/model.pt --out=arch/runs/ru110_sft/eval_chat.md
"""
import argparse
import json
import os
import sys
import time

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
NANO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, NANO)
from arch_adapter import CachedLM, generate_batch, load_arch  # noqa: E402
from chat_format import EOS_TOKEN, USER_TOKEN, build_inference_prompt_ids  # noqa: E402
from chat_questions_ru import load_questions  # noqa: E402

FACTS = [
    ("Какая столица Франции?", ["париж"]), ("Какая столица России?", ["москва"]),
    ("Какая столица Японии?", ["токио"]), ("Какая столица Германии?", ["берлин"]),
    ("Какая столица Италии?", ["рим"]), ("Какая столица Китая?", ["пекин"]),
    ("Какая столица Великобритании?", ["лондон"]), ("Какая столица Испании?", ["мадрид"]),
    ("Кто написал роман «Война и мир»?", ["толст"]), ("Кто написал «Евгения Онегина»?", ["пушкин"]),
    ("Кто написал «Преступление и наказание»?", ["достоевск"]), ("Кто написал «Мастера и Маргариту»?", ["булгаков"]),
    ("Сколько будет 2 плюс 2?", ["4", "четыре"]), ("Сколько будет 12 умножить на 7?", ["84"]),
    ("Сколько дней в неделе?", ["7", "семь"]), ("Сколько месяцев в году?", ["12", "двенадцать"]),
    ("Какая планета ближе всего к Солнцу?", ["меркурий"]), ("Какая самая большая планета Солнечной системы?", ["юпитер"]),
    ("Как называется спутник Земли?", ["лун"]), ("При какой температуре кипит вода (в градусах Цельсия)?", ["100"]),
    ("Какая химическая формула воды?", ["h2o", "h₂o"]), ("Какой газ мы вдыхаем, чтобы жить?", ["кислород"]),
    ("Какая самая длинная река в России?", ["лена", "обь", "енисей", "волга"]), ("Какое самое глубокое озеро в мире?", ["байкал"]),
    ("Какой океан самый большой?", ["тих"]), ("Какая самая высокая гора в мире?", ["эверест", "джомолунгма"]),
    ("В каком году началась Великая Отечественная война?", ["1941"]), ("В каком году закончилась Вторая мировая война?", ["1945"]),
    ("Кто был первым человеком в космосе?", ["гагарин"]), ("В каком году Гагарин полетел в космос?", ["1961"]),
    ("Кто был первым президентом России?", ["ельцин"]), ("Кто основал Санкт-Петербург?", ["пётр", "петр"]),
    ("Сколько ног у паука?", ["8", "восемь"]), ("Какого цвета трава?", ["зелён", "зелен"]),
    ("Как называется детёныш собаки?", ["щен"]), ("Сколько минут в часе?", ["60", "шестьдесят"]),
]


@torch.no_grad()
def generate(m, ids, stop, n, greedy, temp=0.7, top_k=50, rep=1.2, use_cache="graph"):
    out = []
    lm = CachedLM(m, ids, n, "cuda", use_cache)
    for _ in range(n):
        lg = lm.next()
        if greedy:
            nx = int(lg.argmax())
        else:
            if out:
                t = torch.tensor(sorted(set(out)), device="cuda")
                lg[t] = torch.where(lg[t] > 0, lg[t] / rep, lg[t] * rep)
            v, i = (lg / temp).topk(top_k)
            nx = int(i[torch.multinomial(v.softmax(-1), 1)])
        if nx in stop:
            return out, True
        out.append(nx)
        lm.push(nx)
    return out, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=os.path.join(NANO, "tokenizer_ru", "tokenizer.json"))
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--fact_tokens", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64, help="строк генерации за раз на GPU; 0 — по одной, как раньше")
    a = ap.parse_args()
    torch.manual_seed(1337)
    m, tok = load_arch(a.ckpt, "cuda"), Tokenizer.from_file(a.tokenizer)
    stop = {tok.token_to_id(EOS_TOKEN), tok.token_to_id(USER_TOKEN)}

    def ask_all(qs, n, greedy):
        ids = [build_inference_prompt_ids(tok, [{"role": "user", "content": q}]) for q in qs]
        if a.batch > 0:
            outs = generate_batch(m, ids, stop, n, greedy=greedy, batch=a.batch)
        else:
            outs = [generate(m, x, stop, n, greedy) for x in ids]
        return [(tok.decode(out).strip(), out, stopped) for out, stopped in outs]

    res = {"ckpt": a.ckpt, "max_new_tokens": a.max_new_tokens, "fact_tokens": a.fact_tokens, "batch": a.batch,
           "open": [], "facts": []}
    t0 = time.time()
    qs = [cq for cq in load_questions() for _ in range(a.samples)]
    for (cat, q), (text, out, stopped) in zip(qs, ask_all([q for _, q in qs], a.max_new_tokens, False)):
        bg = list(zip(out, out[1:]))
        letters = [c for c in text if c.isalpha()]
        res["open"].append({"cat": cat, "q": q, "a": text, "eos": stopped, "tokens": len(out),
                            "distinct2": len(set(bg)) / len(bg) if bg else 1.0,
                            "ru_ok": sum("а" <= c.lower() <= "я" or c.lower() == "ё" for c in letters) / max(len(letters), 1) > 0.5})
    res["open_sec"] = round(time.time() - t0, 1)
    t0 = time.time()
    for (q, ans), (text, out, stopped) in zip(FACTS, ask_all([q for q, _ in FACTS], a.fact_tokens, True)):
        res["facts"].append({"q": q, "a": text, "eos": stopped, "tokens": len(out), "ok": any(s in text.lower() for s in ans)})
    res["facts_sec"] = round(time.time() - t0, 1)
    o, f = res["open"], res["facts"]
    res["summary"] = {"stop_rate": sum(r["eos"] for r in o) / len(o), "avg_tokens": sum(r["tokens"] for r in o) / len(o),
                      "distinct2": sum(r["distinct2"] for r in o) / len(o), "ru_ok": sum(r["ru_ok"] for r in o) / len(o),
                      "facts_ok": sum(r["ok"] for r in f), "facts_total": len(f), "facts_stop_rate": sum(r["eos"] for r in f) / len(f)}
    cats = {}
    for r in o:
        c = cats.setdefault(r["cat"], [0, 0, 0])
        c[0] += r["eos"]
        c[1] += 1
        c[2] += r["tokens"]
    res["by_cat"] = {k: {"stopped": v[0], "total": v[1], "avg_tokens": round(v[2] / v[1], 1)} for k, v in cats.items()}
    json.dump(res, open(os.path.splitext(a.out)[0] + ".json", "w"), ensure_ascii=False, indent=1)
    md = [f"# Чат-оценка: `{a.ckpt}`\n", "| метрика | значение |", "|---|---|"]
    md += [f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in res["summary"].items()]
    md += ["\n## Открытые вопросы по категориям\n", "| категория | остановился сам | средняя длина, токенов |", "|---|---|---|"]
    md += [f"| {k} | {v['stopped']}/{v['total']} | {v['avg_tokens']} |" for k, v in res["by_cat"].items()]
    md.append("\n## Вопросы с проверяемым ответом (жадная генерация)\n")
    md += [f"- {'✅' if r['ok'] else '❌'} **{r['q']}** → {r['a'][:200]!r}" for r in f]
    md.append("\n## Открытые вопросы (temp 0.7, top_k 50, штраф за повторы 1.2)\n")
    md += [f"### [{r['cat']}] {r['q']}\n\n(eos={r['eos']}, токенов={r['tokens']})\n\n```\n{r['a']}\n```\n" for r in o]
    open(a.out, "w").write("\n".join(md))
    print(json.dumps(res["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
