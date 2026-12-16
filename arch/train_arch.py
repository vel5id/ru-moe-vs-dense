"""
Обучение одного варианта архитектуры на data/arch_ru и оценка:
  - val loss на отложенной Википедии (каждые --eval_every шагов и в конце на всём val);
  - память на факты: точность по группам K (сколько раз биография встречалась в train).

Данные читаются ОДИН раз последовательно: файл делится на S = batch*accum «полос»,
каждая строка батча идёт по своей полосе. Так каждый токен (и каждая биография) виден ровно
один раз — число повторов факта точно равно K.

Запуск из nanoGPT/:
  .venv/bin/python arch/train_arch.py --variant=A_gpt2_adamw --lr=1.2e-3 --out=arch/runs/A
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_arch import ArchConfig, GPTArch  # noqa: E402
from synth_facts import eval_items  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(HERE, "..", "data", "arch_ru")

VARIANTS = {
    # имя: (конфиг модели, оптимизатор скрытых матриц)
    "A_gpt2_adamw": (dict(n_layer=8, n_head=8, n_embd=512), "adamw"),
    "B_modern_adamw": (dict(n_layer=8, n_head=8, n_kv_head=8, n_embd=512, modern=True), "adamw"),
    "C_deep_adamw": (dict(n_layer=16, n_head=6, n_kv_head=6, n_embd=384, modern=True), "adamw"),
    "D_deep_muon": (dict(n_layer=16, n_head=6, n_kv_head=6, n_embd=384, modern=True), "muon"),
    "E_modern_muon": (dict(n_layer=8, n_head=8, n_kv_head=8, n_embd=512, modern=True), "muon"),
}


def make_opt(m, kind, lr, wd):
    hidden, other = m.param_groups()
    other_decay = [p for p in other if p.ndim >= 2]
    other_nodecay = [p for p in other if p.ndim < 2]
    groups = [{"params": other_decay, "weight_decay": wd}, {"params": other_nodecay, "weight_decay": 0.0}]
    opts = []
    if kind == "adamw":
        groups.append({"params": hidden, "weight_decay": wd})
    else:
        opts.append(torch.optim.Muon(hidden, lr=lr, weight_decay=wd, adjust_lr_fn="match_rms_adamw"))
    opts.append(torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=True))
    return opts


@torch.no_grad()
def val_loss(m, val, B, T, n_batches=None, seed=0):
    m.eval()
    n_all = (len(val) - 1) // T
    starts = np.arange(n_all) * T
    if n_batches is not None:
        starts = np.random.default_rng(seed).choice(starts, size=min(n_batches * B, len(starts)), replace=False)
    tot, cnt = 0.0, 0
    for i in range(0, len(starts), B):
        s = starts[i:i + B]
        idx = s[:, None] + np.arange(T + 1)
        xy = torch.from_numpy(val[idx].astype(np.int64)).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(xy[:, :-1], xy[:, 1:])
        tot += loss.item() * len(s)
        cnt += len(s)
    m.train()
    return tot / cnt


@torch.no_grad()
def facts_eval(m, tok, people, bs=1024):
    """Для каждого (человек, атрибут) ранжируем все значения атрибута по сумме log-prob."""
    m.eval()
    seqs, meta = [], []  # meta: (item_id, cand_idx, n_prompt)
    items = []
    for p in people:
        for a, prompt, gold, cands in eval_items(p):
            pid = tok.encode(prompt).ids
            items.append((p["k"], a, gold, len(cands)))
            for ci, c in enumerate(cands):
                seqs.append(pid + tok.encode(c).ids)
                meta.append((len(items) - 1, ci, len(pid)))
    scores = [None] * len(items)
    for it, (_, _, _, nc) in enumerate(items):
        scores[it] = [0.0] * nc
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for b0 in range(0, len(order), bs):
        ids = order[b0:b0 + bs]
        L = max(len(seqs[i]) for i in ids)
        x = torch.zeros(len(ids), L, dtype=torch.long)
        for r, i in enumerate(ids):
            x[r, :len(seqs[i])] = torch.tensor(seqs[i])
        x = x.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = m(x, all_logits=True).float().log_softmax(-1)
        tgt_lp = lp[:, :-1].gather(2, x[:, 1:, None])[..., 0].cpu()
        for r, i in enumerate(ids):
            it, ci, npr = meta[i]
            n = len(seqs[i])
            scores[it][ci] = tgt_lp[r, npr - 1:n - 1].sum().item()
    res = {}
    for (k, a, gold, nc), sc in zip(items, scores):
        hit = max(range(nc), key=lambda j: sc[j]) == gold
        d = res.setdefault(str(k), {}).setdefault(a, [0, 0, 1.0 / nc])
        d[0] += hit
        d[1] += 1
    out = {}
    for k, attrs in res.items():
        out[k] = {a: round(h / n, 4) for a, (h, n, _) in attrs.items()}
        out[k]["mean"] = round(sum(out[k].values()) / len(attrs), 4)
    out["chance"] = {a: round(c, 4) for a, (_, _, c) in next(iter(res.values())).items()}
    m.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--tokens", type=float, default=0, help="0 = весь train.bin один раз")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--facts", type=int, default=1, help="оценивать факты в конце")
    ap.add_argument("--save", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer", "tokenizer.json"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True

    train = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(os.path.join(a.data, "val.bin"), dtype=np.uint16, mode="r")
    B, T, A = a.batch, a.block, a.accum
    S = B * A
    lane = len(train) // S
    steps = (lane - 1) // T
    if a.tokens:
        steps = min(steps, int(a.tokens // (S * T)))
    warm = max(20, int(a.warmup_frac * steps))
    cfg_kw, kind = VARIANTS[a.variant]
    m = GPTArch(ArchConfig(block_size=T, **cfg_kw)).cuda()
    mc = torch.compile(m)
    opts = make_opt(m, kind, a.lr, a.wd)
    base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]
    info = {"variant": a.variant, "opt": kind, "lr": a.lr, "params": m.n_params(),
            "params_nonemb": m.n_params(True), "steps": steps, "tokens_per_step": S * T,
            "train_tokens": steps * S * T, "data": a.data, "tokenizer": a.tokenizer, **cfg_kw}
    print(json.dumps(info), flush=True)
    log = open(os.path.join(a.out, "log.jsonl"), "w")
    log.write(json.dumps(info) + "\n")
    lanes = np.arange(S) * lane
    t0 = time.time()
    for step in range(steps):
        f = step / warm if step < warm else 0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for o, bl in zip(opts, base_lrs):
            for g, l0 in zip(o.param_groups, bl):
                g["lr"] = l0 * f
        tl = 0.0
        for j in range(A):
            idx = lanes[j * B:(j + 1) * B, None] + step * T + np.arange(T + 1)
            xy = torch.from_numpy(train[idx].astype(np.int64)).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = mc(xy[:, :-1], xy[:, 1:]) / A
            loss.backward()
            tl += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        if not math.isfinite(tl):
            print("NaN/inf loss — стоп", flush=True)
            log.write(json.dumps({"step": step, "diverged": True}) + "\n")
            break
        if step % 50 == 0 or step == steps - 1:
            el = time.time() - t0
            rec = {"step": step, "loss": round(tl, 4), "gn": round(gn, 3), "lr": a.lr * f,
                   "tok_s": round((step + 1) * S * T / el), "elapsed_s": round(el)}
            if step % a.eval_every == 0 or step == steps - 1:
                rec["val"] = round(val_loss(m, val, B, T, n_batches=20), 4)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    final = {"final": True, "train_time_s": round(time.time() - t0)}
    final["val_full"] = round(val_loss(m, val, B, T), 4)
    if a.facts:
        tok = Tokenizer.from_file(a.tokenizer)
        people = json.load(open(os.path.join(a.data, "people.json")))
        final["facts"] = facts_eval(m, tok, people)
    print(json.dumps(final, ensure_ascii=False), flush=True)
    log.write(json.dumps(final, ensure_ascii=False) + "\n")
    json.dump({**info, **final}, open(os.path.join(a.out, "result.json"), "w"), ensure_ascii=False, indent=1)
    if a.save:
        torch.save({"model": m.state_dict(), "cfg": cfg_kw, "info": info}, os.path.join(a.out, "model.pt"))


if __name__ == "__main__":
    main()
