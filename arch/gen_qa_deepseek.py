"""
Дистилляция коротких фактических вопросов-ответов (рус.) из DeepSeek API для SFT: ответ начинается с факта
(«Столица Италии — Рим.»), чтобы чат-модель выдавала знание из претрейна, а не «X — страна с богатой историей».

Ключ читается из ~/.config/deepseek_api_key и нигде не печатается. Пары, пересекающиеся с 500 оценочными фактами
(arch/facts_ru_500.jsonl), отбрасываются строгим фильтром: вопрос из набора, или любой ответ набора в тексте пары.
Пишет <out>/qa.jsonl ({"topic","q","a"}), <out>/usage.json (токены и цена), <out>/dropped.jsonl.

Запуск из nanoGPT/:  .venv/bin/python arch/gen_qa_deepseek.py --calls=5 --out=data/distill_qa_ru/pilot
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://api.deepseek.com/chat/completions"
# цены $/1M токенов (api-docs.deepseek.com/quick_start/pricing, 2026-12-14), пиковые — верхняя граница
PRICE = {"deepseek-flash": {"hit": 0.006, "miss": 0.3, "out": 1.2}}

TOPICS = [
    "столицы и крупные города мира", "реки, озёра и моря", "горы и вулканы", "острова и полуострова", "страны и их языки",
    "валюты стран", "русская литература XIX века", "русская литература XX века", "зарубежная классическая литература",
    "детские книги и сказки", "поэты и их стихи", "физика: законы и единицы", "химия: вещества и реакции",
    "биология: животные", "биология: растения", "анатомия человека", "астрономия: планеты и звёзды", "изобретения и изобретатели",
    "математика: понятия и теоремы", "история России: события и даты", "всемирная история: события и даты",
    "правители и государственные деятели", "учёные и их открытия", "композиторы и их произведения",
    "художники и их картины", "архитектура и памятники", "спорт: виды спорта и правила", "кухня народов мира",
    "праздники и традиции", "единицы измерения и счёт", "календарь и время", "транспорт", "профессии и инструменты",
    "музыкальные инструменты", "кино и театр", "мифология", "религии мира", "компьютеры и интернет", "экономика: базовые понятия",
    "география России: регионы и города", "климат и погода", "здоровье и медицина: базовые понятия", "русский язык: грамматика",
]

SYS = ("Ты составляешь обучающие данные для маленькой русской языковой модели. Пиши только по-русски, только проверенные, "
       "общеизвестные факты. Ответ ВСЕГДА начинается с прямого ответа на вопрос: краткое предложение, повторяющее суть "
       "вопроса с ответом (пример: вопрос «Кто написал роман «Обломов»?» → «Роман «Обломов» написал Иван Гончаров.»). "
       "Без вступлений, без «это интересный вопрос», без общих слов вроде «страна с богатой историей».")


FACETS = ["", "Делай упор на вопросы о людях и авторстве (кто?). ", "Делай упор на числа, даты и величины (сколько? когда?). ",
          "Делай упор на названия и определения (как называется? что такое?). ", "Делай упор на места и происхождение (где? откуда?). "]


def user_prompt(topic, n, seed):
    return (f"Тема: {topic}. {FACETS[seed % len(FACETS)]}Составь {n} разных пар вопрос-ответ по этой теме, разной сложности (от школьной до эрудитской), "
            f"с разными формами вопросов (кто, что, где, когда, сколько, как называется, в каком году, из чего). "
            f"Примерно в двух третях пар ответ — одно предложение; в остальных — прямой ответ и затем 1–2 предложения пояснения. "
            f"Не повторяй самые банальные факты, выбирай разнообразные (вариант набора №{seed}). "
            'Верни JSON-объект {"pairs": [{"q": "...", "a": "..."}, ...]}.')


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower().replace("ё", "е"))).strip()


STOP = {"какая", "какой", "какое", "какие", "каком", "сколько", "называется", "столица", "столицей", "написал", "написала",
        "является", "году", "кто", "что", "где", "когда"}
STEM_STOP = {"больш", "наход", "самый", "самая", "самое", "самой", "самым", "какую", "котор", "назыв", "стран", "город",
             "главн", "перво", "перва", "мира", "мире", "земле", "земли", "основ", "насто", "извес"}


def leak_index(path):
    """Для каждого факта: (нормализованный вопрос, основы ответов, основы ключевых слов вопроса/клоуза)."""
    keys = []
    for line in open(path, encoding="utf-8"):
        f = json.loads(line)
        ans = [norm(a.split("|")[0]) for a in f["ans"]]
        ans = [a for a in ans if len(a) >= 4 or (a.isdigit() and len(a) >= 3)]
        words = {w[:5] for w in norm(f["q"] + " " + f["cloze"]).split() if len(w) >= 4 and w not in STOP}
        words -= {a[:5] for a in ans} | STEM_STOP
        keys.append((norm(f["q"]), ans, words))
    return keys


def leaked(q, a, idx):
    """Утечка: тот же вопрос, или в паре есть и ответ факта (как начало слова), и ключевое слово его вопроса."""
    nq, text = norm(q), " " + norm(q + " " + a) + " "
    for fq, ans, words in idx:
        if nq == fq:
            return True
        if any(" " + x in text for x in ans) and any(" " + w in text for w in words):
            return True
    return False


def call(key, model, topic, n, seed, tries=4):
    body = json.dumps({"model": model, "thinking": {"type": "disabled"}, "temperature": 1.0, "max_tokens": 4000, "response_format": {"type": "json_object"},
                       "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user_prompt(topic, n, seed)}]})
    for t in range(tries):
        try:
            req = urllib.request.Request(URL, body.encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
            r = json.load(urllib.request.urlopen(req, timeout=180))
            pairs = json.loads(r["choices"][0]["message"]["content"])["pairs"]
            return topic, [p for p in pairs if isinstance(p, dict) and p.get("q") and p.get("a")], r.get("usage", {})
        except Exception as e:  # noqa: BLE001 — сеть/JSON: повтор с паузой
            err = f"{type(e).__name__}: {str(e)[:120]}"
            print("retry", t, topic, err, file=sys.stderr, flush=True)
            time.sleep(5 * (t + 1))
    return topic, [], {"error": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--calls", type=int, default=5)
    ap.add_argument("--per_call", type=int, default=20)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--facts", default=os.path.join(HERE, "facts_ru_500.jsonl"))
    a = ap.parse_args()
    key = open(os.path.expanduser("~/.config/deepseek_api_key")).read().strip()
    os.makedirs(a.out, exist_ok=True)
    idx = leak_index(a.facts)
    rnd = random.Random(a.seed)
    jobs = [(TOPICS[i % len(TOPICS)], a.seed * 100000 + i // len(TOPICS)) for i in range(a.calls)]
    rnd.shuffle(jobs)
    usage = {"prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0, "completion_tokens": 0, "errors": 0}
    seen, kept, dropped = set(), 0, 0
    with open(os.path.join(a.out, "qa.jsonl"), "a", encoding="utf-8") as fo, \
            open(os.path.join(a.out, "dropped.jsonl"), "a", encoding="utf-8") as fd, ThreadPoolExecutor(a.workers) as ex:
        for topic, pairs, u in ex.map(lambda j: call(key, a.model, j[0], a.per_call, j[1]), jobs):
            if "error" in u:
                usage["errors"] += 1
            for k in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "completion_tokens"):
                usage[k] += u.get(k, 0)
            for p in pairs:
                q, ans = p["q"].strip(), p["a"].strip()
                if norm(q) in seen:
                    continue
                seen.add(norm(q))
                rec = {"topic": topic, "q": q, "a": ans}
                if leaked(q, ans, idx):
                    dropped += 1
                    fd.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    kept += 1
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    pr = PRICE.get(a.model)
    cost = None if not pr else round((usage["prompt_cache_hit_tokens"] * pr["hit"] + usage["prompt_cache_miss_tokens"] * pr["miss"]
                                      + usage["completion_tokens"] * pr["out"]) / 1e6, 4)
    res = {"model": a.model, "calls": a.calls, "kept": kept, "dropped_leak": dropped, "usage": usage, "cost_usd_peak_upper": cost}
    json.dump(res, open(os.path.join(a.out, "usage.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    sys.exit(main())
