"""
Подробный разбор кластеров FineWeb-2 (после cluster_fineweb.py): восстанавливает ту же выборку вместе с
метаданными (url, language_score, minhash_cluster_size), пересчитывает эмбеддинги, сохраняет центроиды
(centroids.npy — нужны, чтобы разметить весь корпус) и пишет по каждому кластеру статистику, топ доменов
и случайные примеры в clusters_detail.md / clusters_detail.json.

Запуск из nanoGPT/:  .venv/bin/python arch/analyze_clusters.py
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import statistics
import sys
from urllib.parse import urlparse

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cluster_fineweb import FW, Embedder  # noqa: E402

COLS = ["text", "url", "language_score", "minhash_cluster_size"]
WORD = re.compile(r"\w+")


def sample_rows(n, seed):
    """Та же выборка, что sample_docs() в cluster_fineweb.py, но с метаданными."""
    r = random.Random(seed)
    groups = [(f, g) for f in sorted(glob.glob(os.path.join(FW, "*.parquet")))
              for g in range(pq.ParquetFile(f).num_row_groups)]
    r.shuffle(groups)
    rows = []
    for f, g in groups:
        t = pq.ParquetFile(f).read_row_group(g, columns=COLS).to_pydict()
        m = len(t["text"])
        for i in r.sample(range(m), min(m, max(1, n // 50))):
            rows.append({c: t[c][i] for c in COLS})
        if len(rows) >= n:
            break
    return rows[:n]


def text_stats(t):
    w = WORD.findall(t.lower())
    letters = [ch for ch in t if ch.isalpha()]
    cyr = sum("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in letters)
    lines = [x for x in t.split("\n") if x.strip()]
    return {"chars": len(t), "uniq_words": len(set(w)) / max(1, len(w)), "cyr": cyr / max(1, len(letters)),
            "line_len": len(t) / max(1, len(lines)),
            "alpha": len(letters) / max(1, len(t))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "runs", "fineweb_clusters"))
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--examples", type=int, default=6)
    a = ap.parse_args()
    assign = np.load(os.path.join(a.dir, "assign.npy"))
    old = {c["id"]: c for c in json.load(open(os.path.join(a.dir, "clusters.json")))["clusters"]}
    rows = sample_rows(a.n, a.seed)
    assert len(rows) == len(assign), (len(rows), len(assign))
    emb = Embedder("cuda" if torch.cuda.is_available() else "cpu")
    X = emb([r["text"] for r in rows])
    k = int(assign.max()) + 1
    A = torch.from_numpy(assign)
    C = torch.stack([F.normalize(X[A == j].mean(0), dim=0) if (A == j).any() else torch.zeros(X.shape[1])
                     for j in range(k)])
    re_assign = (X @ C.T).argmax(1)
    agree = (re_assign == A).float().mean().item()
    print(f"согласие переназначения по центроидам с assign.npy: {agree:.4f}", flush=True)
    np.save(os.path.join(a.dir, "centroids.npy"), C.numpy())
    total_chars = sum(len(r["text"]) for r in rows)
    rr = random.Random(1)
    out = []
    for j in range(k):
        idx = (A == j).nonzero().squeeze(1).tolist()
        if not idx:
            continue
        st = [text_stats(rows[i]["text"]) for i in idx]
        dom = collections.Counter(urlparse(rows[i]["url"] or "").netloc.removeprefix("www.") for i in idx)
        sims = (X[idx] @ C[j])
        med = lambda key: round(statistics.median(s[key] for s in st), 3)  # noqa: E731
        out.append({
            "id": j, "docs": len(idx), "share_docs": round(len(idx) / len(rows), 4),
            "share_chars": round(sum(s["chars"] for s in st) / total_chars, 4),
            "median_chars": int(med("chars")), "median_uniq_words": med("uniq_words"),
            "median_cyr": med("cyr"), "median_line_len": med("line_len"), "median_alpha": med("alpha"),
            "mean_lang_score": round(statistics.mean(rows[i]["language_score"] for i in idx), 3),
            "mean_minhash_cluster": round(statistics.mean(rows[i]["minhash_cluster_size"] for i in idx), 1),
            "cohesion": round(sims.mean().item(), 3),
            "domains": len(dom), "top_domain_share": round(dom.most_common(1)[0][1] / len(idx), 3),
            "top_domains": dom.most_common(8),
            "summary": old.get(j, {}).get("summary"),
            "examples": [{"url": rows[i]["url"], "text": rows[i]["text"][:500]}
                         for i in rr.sample(idx, min(a.examples, len(idx)))],
        })
    out.sort(key=lambda c: -c["share_chars"])
    json.dump({"n": len(rows), "k": k, "agree": agree, "clusters": out},
              open(os.path.join(a.dir, "clusters_detail.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(a.dir, "clusters_detail.md"), "w", encoding="utf-8") as f:
        f.write(f"# FineWeb-2 ru: подробный разбор {k} кластеров ({len(rows)} документов)\n\n")
        for c in out:
            f.write(f"## #{c['id']} — {c['share_docs'] * 100:.1f}% документов, {c['share_chars'] * 100:.1f}% текста\n\n"
                    f"- медиана длины {c['median_chars']} симв.; доля уникальных слов {c['median_uniq_words']}; "
                    f"кириллица {c['median_cyr']}; длина строки {c['median_line_len']}; буквы {c['median_alpha']}\n"
                    f"- language_score {c['mean_lang_score']}; minhash_cluster_size {c['mean_minhash_cluster']}; "
                    f"плотность {c['cohesion']}; доменов {c['domains']}, крупнейший — {c['top_domain_share'] * 100:.0f}%\n"
                    f"- топ доменов: {', '.join(f'{d} ({n})' for d, n in c['top_domains'])}\n\n"
                    f"**Резюме:** {c['summary']}\n\n")
            for e in c["examples"]:
                f.write(f"> `{e['url']}`  \n> " + e["text"].replace("\n", " ") + "\n>\n")
            f.write("\n")
    print("готово:", os.path.join(a.dir, "clusters_detail.md"))


if __name__ == "__main__":
    main()
