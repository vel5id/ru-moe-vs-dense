"""
DPO поверх SFT-модели (MoE-24/64 после arch/sft_ru110.py).

gen   — модель жадно отвечает на вопросы из дистиллированных пар DeepSeek (data/distill_qa_ru/full/qa.jsonl,
        500 фактов оценки оттуда уже вычищены). Ответ сверяется с эталоном по ключевым словам эталона,
        которых нет в вопросе (основы по 5 букв, числа целиком). Ни одного ключа → пара
        (chosen = эталон DeepSeek, rejected = собственный ответ модели). Пишет pairs.jsonl и статистику.
train — DPO (Rafailov et al. 2023) против замороженной копии исходной модели (логвероятности reference считаются
        один раз заранее) + небольшая NLL по chosen (--alpha), роутер заморожен. Сохраняет <out>/model.pt
        в формате sft_ru110 ({"model", "cfg", "info"}) и log.jsonl.

Запуск из nanoGPT/:
  .venv/bin/python arch/dpo_ru.py gen   --sft=arch/runs/post24/D_v3_noroute/model.pt --out=arch/runs/dpo24/pairs.jsonl
  .venv/bin/python arch/dpo_ru.py train --sft=arch/runs/post24/D_v3_noroute/model.pt --pairs=arch/runs/dpo24/pairs.jsonl --out=arch/runs/dpo24/b01_lr1e-6
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
NANO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, NANO)
from arch_adapter import load_arch  # noqa: E402
from chat_format import EOS_TOKEN, USER_TOKEN, build_inference_prompt_ids, encode_chat  # noqa: E402
from eval_facts import greedy_many  # noqa: E402
from model_arch import ArchConfig, GPTArch  # noqa: E402

TOK = os.path.join(NANO, "tokenizer_ru", "tokenizer.json")
QA = os.path.join(NANO, "data", "distill_qa_ru", "full", "qa.jsonl")
STOP = {"который", "которая", "которое", "которые", "также", "этого", "этот", "была", "было", "были", "является",
        "году", "года", "годах", "время", "свой", "своей", "своего", "очень", "более", "после", "перед", "между",
        "через", "около", "можно", "нужно", "всего", "самый", "самая", "самое", "самым", "называется", "считается"}


def words(s):
    return re.findall(r"[a-zа-яё0-9]+", s.lower().replace("ё", "е"))


def stems(ws):
    return {w if w.isdigit() else w[:5] for w in ws}


def keys(q, a):
    qs = stems(words(q))
    return {s for s in stems(w for w in words(a) if (w.isdigit() or len(w) >= 4) and w not in STOP) if s not in qs}


def cmd_gen(a):
    tok = Tokenizer.from_file(TOK)
    eos, usr = tok.token_to_id(EOS_TOKEN), tok.token_to_id(USER_TOKEN)
    qa = [json.loads(x) for x in open(QA, encoding="utf-8")]
    random.Random(a.seed).shuffle(qa)
    m = load_arch(a.sft, "cuda")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    st = {"asked": 0, "no_keys": 0, "right": 0, "partial": 0, "wrong": 0}
    t0 = time.time()
    todo = []
    for r in qa[:a.n]:
        if len(r["a"]) > a.max_ref_chars or "?" in r["a"]:  # длинные/сомневающиеся эталоны DeepSeek не берём
            st["bad_ref"] = st.get("bad_ref", 0) + 1
            continue
        k = keys(r["q"], r["a"])
        if not k:
            st["no_keys"] += 1
            continue
        todo.append((r, k))
    ids = [build_inference_prompt_ids(tok, [{"role": "user", "content": r["q"]}]) for r, _ in todo]
    outs = greedy_many(m, ids, {eos, usr}, a.max_new_tokens, "cuda", a.batch)
    with open(a.out, "w", encoding="utf-8") as f:
        for (r, k), (out, _) in zip(todo, outs):
            st["asked"] += 1
            ans = tok.decode(out).strip()
            cov = len(k & stems(words(ans))) / len(k)
            if cov >= 0.5:
                st["right"] += 1
            elif cov > 0 or not ans:
                st["partial"] += 1
            else:
                st["wrong"] += 1
                f.write(json.dumps({"q": r["q"], "chosen": r["a"], "rejected": ans, "keys": sorted(k)}, ensure_ascii=False) + "\n")
            if st["asked"] % 500 == 0:
                print(json.dumps({**st, "min": round((time.time() - t0) / 60, 1)}), flush=True)
    st["min"] = round((time.time() - t0) / 60, 1)
    json.dump(st, open(a.out + ".stats.json", "w"), indent=1)
    print(json.dumps(st), flush=True)


def encode(tok, q, ans):
    ids, lab = encode_chat(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": ans}])
    return ids, lab


def seq_logp(m, batch, dev="cuda"):
    """Сумма логвероятностей токенов ответа (labels != -1) для каждой последовательности батча."""
    L = max(len(i) for i, _ in batch)
    x = torch.zeros(len(batch), L, dtype=torch.long)
    y = torch.full((len(batch), L), -1, dtype=torch.long)
    for r, (ids, lab) in enumerate(batch):
        x[r, :len(ids)] = torch.tensor(ids)
        y[r, :len(lab)] = torch.tensor(lab)
    x, y = x.to(dev), y.to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = m(x[:, :-1], all_logits=True)
    tgt = y[:, 1:]
    lp = torch.log_softmax(logits.float(), -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    msk = (tgt != -1).float()
    return (lp * msk).sum(-1), msk.sum(-1)


def cmd_train(a):
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = Tokenizer.from_file(TOK)
    pairs = [json.loads(x) for x in open(a.pairs, encoding="utf-8")]
    random.Random(a.seed).shuffle(pairs)
    if a.max_pairs:
        pairs = pairs[:a.max_pairs]
    n_val = max(50, len(pairs) // 20)
    val, tr = pairs[:n_val], pairs[n_val:]
    enc = [(encode(tok, p["q"], p["chosen"]), encode(tok, p["q"], p["rejected"])) for p in pairs]
    ck = torch.load(a.sft, map_location="cuda", weights_only=False)
    cfg = dict(ck["cfg"])
    cfg["aux_coef"] = 0.0
    m = GPTArch(ArchConfig(block_size=1024, **cfg)).cuda()
    m.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    if cfg.get("n_expert"):
        m.set_runtime(moe_impl="triton")
    for n, p in m.named_parameters():
        if ".mlp.router." in n:
            p.requires_grad_(False)
    # reference = исходная SFT-модель: логвероятности один раз заранее
    m.eval()
    ref = []
    with torch.no_grad():
        for i in range(0, len(enc), a.micro):
            ch = enc[i:i + a.micro]
            lc, _ = seq_logp(m, [c for c, _ in ch])
            lr_, _ = seq_logp(m, [r for _, r in ch])
            ref += list(zip(lc.tolist(), lr_.tolist()))
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for p in trainable if p.ndim >= 2], "weight_decay": 0.0},
                             {"params": [p for p in trainable if p.ndim < 2], "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    tr_idx = list(range(n_val, len(pairs)))
    per_step = a.micro * a.accum
    steps = max(1, int(len(tr_idx) * a.epochs) // per_step)
    order = []
    rng = random.Random(a.seed + 1)
    while len(order) < steps * per_step:
        o = tr_idx[:]
        rng.shuffle(o)
        order += o
    warm = max(5, steps // 10)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "w")
    info = {"sft": a.sft, "pairs": a.pairs, "n_train": len(tr), "n_val": len(val), "beta": a.beta, "alpha": a.alpha,
            "lr": a.lr, "steps": steps, "pairs_per_step": per_step, "epochs": a.epochs, "router": "frozen",
            "trainable_params": sum(p.numel() for p in trainable)}
    print(json.dumps(info), flush=True)
    log.write(json.dumps(info) + "\n")

    def dpo_terms(idx, train):
        ch = [enc[i] for i in idx]
        lc, nc = seq_logp(m, [c for c, _ in ch])
        lr_, _ = seq_logp(m, [r for _, r in ch])
        rc = torch.tensor([ref[i][0] for i in idx], device="cuda")
        rr = torch.tensor([ref[i][1] for i in idx], device="cuda")
        margin = a.beta * ((lc - rc) - (lr_ - rr))
        loss = -F.logsigmoid(margin).mean() + a.alpha * (-(lc / nc)).mean()
        return loss, margin.detach(), (lc - rc).detach(), (lr_ - rr).detach()

    @torch.no_grad()
    def evaluate():
        m.eval()
        ms, acc = [], []
        for i in range(0, n_val, a.micro):
            _, mg, _, _ = dpo_terms(list(range(i, min(i + a.micro, n_val))), False)
            ms += mg.tolist()
            acc += (mg > 0).float().tolist()
        m.train()
        return round(sum(ms) / len(ms), 4), round(sum(acc) / len(acc), 4)

    t0 = time.time()
    m.train()
    for step in range(steps):
        lr = a.lr * (step + 1) / warm if step < warm else a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
        for g in opt.param_groups:
            g["lr"] = lr
        tot = 0.0
        acc = dc = dr = 0.0
        for k in range(a.accum):
            idx = order[(step * a.accum + k) * a.micro:(step * a.accum + k + 1) * a.micro]
            loss, mg, c, r = dpo_terms(idx, True)
            (loss / a.accum).backward()
            tot += loss.item() / a.accum
            acc += (mg > 0).float().mean().item() / a.accum
            dc += c.mean().item() / a.accum
            dr += r.mean().item() / a.accum
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if not math.isfinite(tot):
            print("NaN/inf — стоп", flush=True)
            return 1
        if step % 10 == 0 or step == steps - 1:
            rec = {"step": step, "loss": round(tot, 4), "acc": round(acc, 3), "dlogp_chosen": round(dc, 3),
                   "dlogp_rejected": round(dr, 3), "lr": lr, "min": round((time.time() - t0) / 60, 1)}
            if step % 50 == 0 or step == steps - 1:
                rec["val_margin"], rec["val_acc"] = evaluate()
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    info.update(final=rec, minutes=round((time.time() - t0) / 60, 1))
    torch.save({"model": m.state_dict(), "cfg": ck["cfg"], "info": info}, os.path.join(a.out, "model.pt"))
    json.dump(info, open(os.path.join(a.out, "result.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({"final": True, **info}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "train"])
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--n", type=int, default=6000, help="gen: сколько вопросов задать")
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--max_ref_chars", type=int, default=300, help="gen: эталоны длиннее — пропускать")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.2, help="вес NLL по chosen (на токен)")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--max_pairs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64, help="gen: строк генерации за раз; 0 — по одной, как раньше")
    a = ap.parse_args()
    return cmd_gen(a) if a.cmd == "gen" else cmd_train(a)


if __name__ == "__main__":
    sys.exit(main())
