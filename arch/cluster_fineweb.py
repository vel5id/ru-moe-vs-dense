"""
Кластеризация выборки FineWeb-2 (ru) методом k-NLPmeans (Diaz-Rodriguez, arXiv:2502.09667, ICLR 2026):
обычный k-means на эмбеддингах документов, но на шагах --summary_every центроид кластера заменяется
эмбеддингом его извлекающего резюме (q предложений, ближайших к центроиду — «Centroid»-суммаризатор,
без LLM). Резюме читаемы — по ним видно, из чего состоит корпус.

Эмбеддинги: intfloat/multilingual-e5-small (префикс "passage: ", mean pooling, L2-нормировка).

Запуск из nanoGPT/:  .venv/bin/python arch/cluster_fineweb.py --n=40000 --k=40
"""
import argparse
import glob
import json
import os
import random
import re

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
FW = os.path.join(ROOT, "data", "fineweb2_ru", "data", "rus_Cyrl", "train")
SENT = re.compile(r"(?<=[.!?…])\s+")


def sample_docs(n, seed):
    """Равномерная выборка документов из обоих parquet-файлов (по случайным row group)."""
    r = random.Random(seed)
    groups = [(f, g) for f in sorted(glob.glob(os.path.join(FW, "*.parquet")))
              for g in range(pq.ParquetFile(f).num_row_groups)]
    r.shuffle(groups)
    docs = []
    for f, g in groups:
        col = pq.ParquetFile(f).read_row_group(g, columns=["text"]).column("text").to_pylist()
        docs += r.sample(col, min(len(col), max(1, n // 50)))
        if len(docs) >= n:
            break
    return docs[:n]


class Embedder:
    def __init__(self, dev):
        name = "intfloat/multilingual-e5-small"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.m = AutoModel.from_pretrained(name, torch_dtype=torch.float16).to(dev).eval()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, texts, bs=128, max_len=512):
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok(["passage: " + t for t in texts[i:i + bs]], max_length=max_len, truncation=True,
                         padding=True, return_tensors="pt").to(self.dev)
            h = self.m(**b).last_hidden_state
            mask = b["attention_mask"][..., None].to(h.dtype)
            out.append(F.normalize(((h * mask).sum(1) / mask.sum(1)).float(), dim=-1).cpu())
        return torch.cat(out)


def kmeanspp(X, k, g):
    c = [X[torch.randint(len(X), (1,), generator=g)].squeeze(0)]
    d = torch.full((len(X),), float("inf"))
    for _ in range(k - 1):
        d = torch.minimum(d, 1 - X @ c[-1])
        c.append(X[torch.multinomial(d.clamp(min=0) + 1e-12, 1, generator=g)].squeeze(0))
    return torch.stack(c)


def summarize(emb, docs, X, assign, C, j, q, near_docs=30):
    """Centroid-суммаризатор: из ближайших к центроиду документов берём q предложений, ближайших к центроиду."""
    idx = (assign == j).nonzero().squeeze(1)
    if len(idx) == 0:
        return None, None
    top = idx[(X[idx] @ C[j]).argsort(descending=True)[:near_docs]]
    sents = [s.strip() for i in top.tolist() for s in SENT.split(docs[i][:3000]) if 30 <= len(s.strip()) <= 400]
    if len(sents) < q:
        return None, None
    se = emb(sents, max_len=128)
    pick = (se @ C[j]).argsort(descending=True)[:q].tolist()
    summary = " ".join(sents[i] for i in pick)
    return summary, emb([summary])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--summary_every", type=int, default=5)
    ap.add_argument("--q", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "fineweb_clusters"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    docs = sample_docs(a.n, a.seed)
    print(f"документов: {len(docs)}", flush=True)
    emb = Embedder(dev)
    X = emb(docs)
    g = torch.Generator().manual_seed(a.seed)
    C = kmeanspp(X, a.k, g)
    summaries = [None] * a.k
    for it in range(1, a.iters + 1):
        assign = (X @ C.T).argmax(1)
        for j in range(a.k):
            m = assign == j
            if m.any():
                C[j] = F.normalize(X[m].mean(0), dim=0)
        if it % a.summary_every == 0 and it <= a.iters - a.summary_every:  # в конце — чистые шаги k-means
            for j in range(a.k):
                s, e = summarize(emb, docs, X, assign, C, j, a.q)
                if s is not None:
                    summaries[j], C[j] = s, e
        inertia = (1 - (X * C[assign]).sum(1)).mean().item()
        print(f"итерация {it}: средняя косинусная дистанция {inertia:.4f}", flush=True)
    assign = (X @ C.T).argmax(1)
    for j in range(a.k):  # финальные резюме для итогового разбиения
        s, _ = summarize(emb, docs, X, assign, C, j, a.q)
        summaries[j] = s or summaries[j]
    clusters = []
    for j in range(a.k):
        idx = (assign == j).nonzero().squeeze(1)
        if len(idx) == 0:
            continue
        near = idx[(X[idx] @ C[j]).argsort(descending=True)[:3]].tolist()
        clusters.append({"id": j, "docs": len(idx), "share": round(len(idx) / len(docs), 4),
                         "chars_share": round(sum(len(docs[i]) for i in idx.tolist()) / sum(map(len, docs)), 4),
                         "summary": summaries[j], "examples": [docs[i][:300] for i in near]})
    clusters.sort(key=lambda c: -c["share"])
    json.dump({"n": len(docs), "k": a.k, "clusters": clusters}, open(os.path.join(a.out, "clusters.json"), "w"),
              ensure_ascii=False, indent=1)
    np.save(os.path.join(a.out, "assign.npy"), assign.numpy())
    with open(os.path.join(a.out, "clusters.md"), "w", encoding="utf-8") as f:
        f.write(f"# FineWeb-2 ru: {a.k} кластеров k-NLPmeans на {len(docs)} документах\n\n")
        for c in clusters:
            f.write(f"## #{c['id']} — {c['share'] * 100:.1f}% документов, {c['chars_share'] * 100:.1f}% текста\n\n"
                    f"**Резюме:** {c['summary']}\n\n")
            for e in c["examples"]:
                f.write("> " + e.replace("\n", " ") + "\n>\n")
            f.write("\n")
    print("готово:", os.path.join(a.out, "clusters.md"))


if __name__ == "__main__":
    main()
