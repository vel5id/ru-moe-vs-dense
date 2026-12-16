"""
Дообучение русской модели (E-110M или MoE-110M) отвечать на вопросы: data/instruction_ru (arch/prepare_sft_ru.py).

Каждый пример виден ровно --epochs раз (перестановка строк на эпоху), AdamW, косинус с разогревом, bf16.
На выходе <out>/model.pt в том же формате, что после претрейна ({"model", "cfg", "info"}), и log.jsonl.

Запуск из nanoGPT/:  .venv/bin/python arch/sft_ru110.py --init=arch/runs/ru110/model.pt --out=arch/runs/ru110_sft
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_arch import ArchConfig, GPTArch  # noqa: E402

T = 1024


def rows(d, split):
    ids = np.memmap(os.path.join(d, f"{split}_input_ids.bin"), dtype=np.int16, mode="r").reshape(-1, T)
    lab = np.memmap(os.path.join(d, f"{split}_labels.bin"), dtype=np.int16, mode="r").reshape(-1, T)
    return ids, lab


def batch(ids, lab, idx):
    # в данных цель записана на той же позиции, что и сам токен → сдвигаем на один: вход t предсказывает токен t+1
    idx = np.sort(idx)
    x = torch.from_numpy(ids[idx].astype(np.int64)).cuda()
    y = torch.from_numpy(lab[idx].astype(np.int64)).cuda()
    return x[:, :-1], y[:, 1:]


@torch.no_grad()
def val_loss(m, ids, lab, B):
    m.eval()
    tot = cnt = 0.0
    for i in range(0, len(ids), B):
        x, y = batch(ids, lab, np.arange(i, min(i + B, len(ids))))
        n = (y != -1).sum().item()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot += m(x, y).item() * n
        cnt += n
    m.train()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", default=os.path.join(HERE, "..", "data", "instruction_ru"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min_lr", type=float, default=5e-6)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--warmup_frac", type=float, default=0.04)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--max_steps", type=int, default=0, help=">0 → остановиться раньше (проба); расписание не меняется")
    ap.add_argument("--pretrain_data", default="", help="каталог с train.bin претрейна → подмешивать его против забывания")
    ap.add_argument("--pretrain_every", type=int, default=8, help="каждый N-й микробатч — окна претрейна (loss по всем токенам)")
    ap.add_argument("--train", default="all", choices=["all", "noroute", "nonmoe"],
                    help="noroute: роутер заморожен; nonmoe: заморожены роутер и эксперты (ST-MoE: учить только не-MoE параметры)")
    ap.add_argument("--aux_coef", type=float, default=None, help="переопределить вес штрафа балансировки (0 = выкл.)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--moe_impl", default="triton", choices=["bmm", "grouped", "triton"], help="реализация MoE (та же математика)")
    ap.add_argument("--ckpt_every", type=int, default=150, help="сохранять <out>/ckpt.pt для продолжения после прерывания (0 = нет)")
    ap.add_argument("--duty", type=float, default=1.0, help="<1 → пауза после шага, GPU занят примерно эту долю времени")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    ck = torch.load(a.init, map_location="cuda", weights_only=False)
    cfg = ck["cfg"]
    if cfg.get("n_expert"):
        torch._dynamo.config.capture_scalar_outputs = True
    acfg = dict(cfg)
    if a.aux_coef is not None:
        acfg["aux_coef"] = a.aux_coef
    m = GPTArch(ArchConfig(block_size=T, **acfg)).cuda()
    m.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    if cfg.get("n_expert"):
        m.set_runtime(moe_impl=a.moe_impl)
    frozen = (".mlp.router.",) if a.train == "noroute" else (".mlp.",) if a.train == "nonmoe" else ()
    if frozen and not cfg.get("n_expert"):
        raise SystemExit("--train=" + a.train + " только для MoE")
    for n, p in m.named_parameters():
        if any(f in n for f in frozen):
            p.requires_grad_(False)
    mc = torch.compile(m)
    trainable = [p for p in m.parameters() if p.requires_grad]
    decay = [p for p in trainable if p.ndim >= 2]
    nodecay = [p for p in trainable if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    tr_ids, tr_lab = rows(a.data, "train")
    va_ids, va_lab = rows(a.data, "val")
    pre = np.memmap(os.path.join(a.pretrain_data, "train.bin"), dtype=np.uint16, mode="r") if a.pretrain_data else None
    n_pre = a.accum // a.pretrain_every if pre is not None else 0  # микробатчей претрейна на шаг
    per_step = a.batch * (a.accum - n_pre)
    steps = int(len(tr_ids) * a.epochs // per_step)
    prng = np.random.default_rng(1)
    warm = max(10, int(a.warmup_frac * steps))
    rng = np.random.default_rng(0)
    order = np.concatenate([rng.permutation(len(tr_ids)) for _ in range(math.ceil(a.epochs))])
    info = {"init": a.init, "cfg": cfg, "lr": a.lr, "epochs": a.epochs, "steps": steps, "train_rows": len(tr_ids),
            "val_rows": len(va_ids), "rows_per_step": per_step, "data": os.path.abspath(a.data),
            "pretrain_data": a.pretrain_data or None, "train": a.train, "aux_coef": a.aux_coef, "seed": a.seed,
            "trainable_params": sum(p.numel() for p in trainable), "pretrain_microbatches_per_step": n_pre}
    print(json.dumps(info), flush=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    log.write(json.dumps(info) + "\n")
    t0, best = time.time(), None
    last = min(steps, a.max_steps) if a.max_steps else steps
    start, ckp = 0, os.path.join(a.out, "ckpt.pt")
    if a.ckpt_every and os.path.exists(ckp):  # продолжение после прерывания: веса, AdamW, генератор окон претрейна
        st = torch.load(ckp, map_location="cuda", weights_only=False)
        m.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        prng.bit_generator.state = st["prng"]
        start, best = st["step"] + 1, st["best"]
        print(json.dumps({"resume_from": st["step"]}), flush=True)
    for step in range(start, last):
        ts = time.time()
        lr = a.lr * (step + 1) / warm if step < warm else a.min_lr + 0.5 * (a.lr - a.min_lr) * (
            1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for g in opt.param_groups:
            g["lr"] = lr
        tl = pl = 0.0
        sft_k = 0
        for k in range(a.accum):
            is_pre = bool(n_pre) and k % a.pretrain_every == a.pretrain_every - 1
            if is_pre:
                st = prng.integers(0, len(pre) - T, a.batch)
                w = torch.from_numpy(np.stack([pre[i:i + T] for i in st]).astype(np.int64)).cuda()
                x, y = w[:, :-1], w[:, 1:]
            else:
                j = step * (a.accum - n_pre) + sft_k
                sft_k += 1
                x, y = batch(tr_ids, tr_lab, order[j * a.batch:(j + 1) * a.batch])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, parts = mc(x, y, parts=True)
            (loss / a.accum).backward()
            if is_pre:
                pl += parts["ce"].item() / n_pre
            else:
                tl += parts["ce"].item() / (a.accum - n_pre)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if a.ckpt_every and (step + 1) % a.ckpt_every == 0 and step + 1 < last:
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "prng": prng.bit_generator.state, "step": step, "best": best},
                       ckp + ".tmp")
            os.replace(ckp + ".tmp", ckp)
        if a.duty < 1:
            torch.cuda.synchronize()
            time.sleep((time.time() - ts) * (1 - a.duty) / a.duty)
        if not math.isfinite(tl):
            print("NaN/inf loss — стоп", flush=True)
            return 1
        if step % 20 == 0 or step == last - 1:
            rec = {"step": step, "loss": round(tl, 4), "lr": lr, "min": round((time.time() - t0) / 60, 1)}
            if n_pre:
                rec["pre_loss"] = round(pl, 4)
            if step % a.eval_every == 0 or step == last - 1:
                rec["val"] = round(val_loss(m, va_ids, va_lab, a.batch), 4)
                best = rec["val"] if best is None else min(best, rec["val"])
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    info.update(final_val=rec.get("val"), best_val=best, minutes=round((time.time() - t0) / 60, 1), steps_done=last)
    torch.save({"model": m.state_dict(), "cfg": cfg, "info": info}, os.path.join(a.out, "model.pt"))
    json.dump(info, open(os.path.join(a.out, "result.json"), "w"), ensure_ascii=False, indent=1)
    if os.path.exists(ckp):
        os.remove(ckp)
    print(json.dumps({"final": True, **info}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
