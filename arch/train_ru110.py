"""
Обучение E-110M (E_modern_muon в размере базовой модели: 12 слоёв × 768, контекст 1024) на data/ru110.

Долгий прогон на домашнем ПК, поэтому:
  - чекпойнт каждые --ckpt_every шагов (атомарно), при перезапуске обучение продолжается с него;
  - регулятор нагрузки: файл <out>/duty с числом 0.1–1.0 (доля времени, когда GPU считает);
    читается каждый шаг — можно менять на лету:  echo 0.5 > arch/runs/ru110/duty
  - пауза: создать файл <out>/PAUSE (обучение ждёт, пока его не удалят).

Флаги оптимизаций (по умолчанию — прежний цикл побитово; --gpu_accum и --prefetch 2 включены с 2026-12-13,
числа те же): --seed, --no_save, --final_val_seqs, --gpu_accum/--no-gpu_accum,
--prefetch, --compile_mode, --act_ckpt/--moe_impl (model.set_runtime), --fp8, --sched/--decay_frac,
--ema_beta/--ema_every, --ramp_frac/--ramp_start_accum.

Запуск из nanoGPT/:
  nice -n 10 .venv/bin/python arch/train_ru110.py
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
from train_arch import make_opt, val_loss  # noqa: E402
from train_sched import EMA, accum_at, lr_factor  # noqa: E402

CFG = dict(n_layer=12, n_head=12, n_kv_head=12, n_embd=768, modern=True)


def read_duty(out):
    try:
        return min(1.0, max(0.1, float(open(os.path.join(out, "duty")).read().strip())))
    except (OSError, ValueError):
        return 1.0


def runtime_setup(m, a):
    """--act_ckpt/--moe_impl → m.set_runtime, --fp8 → fp8.convert_fp8 (до make_opt и компиляции).
    → словарь нестандартных флагов для info (пустой — всё как раньше)."""
    run = {}
    rt = {}
    if a.act_ckpt:
        rt["act_ckpt"] = a.act_ckpt
    impl = a.moe_impl
    if impl is None and a.n_expert > 0 and torch.cuda.is_available():
        impl = "triton"  # ядра moe_triton: та же математика, шаг MoE-24 7.83 → 4.92 с (runs/speed4/RESULTS.md)
    if impl is not None:
        rt["moe_impl"] = impl
    if rt:
        if not hasattr(m, "set_runtime"):
            raise SystemExit(f"{sorted(rt)}: в этой версии model_arch нет GPTArch.set_runtime")
        m.set_runtime(**rt)
        run.update(rt)
    if a.fp8 != "off":
        try:
            import fp8
        except ImportError as e:
            raise SystemExit(f"--fp8 {a.fp8}: нет модуля fp8 ({e})")
        ok, why = fp8.supported()
        if not ok:
            raise SystemExit(f"--fp8 {a.fp8}: не поддерживается: {why}")
        rep = fp8.convert_fp8(m, scope=a.fp8)
        m.cuda()
        run["fp8"] = {"scope": a.fp8, "converted": len(rep.get("converted", []))}
    for k in ("seed", "final_val_seqs", "compile_mode", "ema_beta", "ramp_frac"):
        if getattr(a, k):
            run[k] = getattr(a, k)
    if a.prefetch != 2:  # 2026-12-13: в запись — только отличие от умолчания (2)
        run["prefetch"] = a.prefetch
    if not a.gpu_accum:
        run["gpu_accum"] = False
    if a.sched != "cos":
        run.update(sched=a.sched, decay_frac=a.decay_frac)
    if a.ema_beta:
        run["ema_every"] = a.ema_every
    if a.ramp_frac:
        run["ramp_start_accum"] = a.ramp_start_accum
    return run


def gpu_accum_sync(m, rows, keys, gn, tens, A):
    """--gpu_accum: шаг балансировки и все значения журнала одной передачей на CPU.
    Арифметика сложения та же, что у пути с .item() (числа те же побитово)."""
    vec = [gn.detach().float().reshape(1)]
    cnt = tens.get("counts")
    share = gsh = None
    if cnt is not None:
        m.update_expert_bias(cnt, tens["q"] / A if "q" in tens else None)
        share = cnt / cnt.sum(-1, keepdim=True) * cnt.size(-1)
        gsh = tens["gmass"] / tens["gmass"].sum(-1, keepdim=True) * cnt.size(-1)
        vec.append(torch.stack([share.max().float(), (share < 0.1).sum().float(),
                                gsh.max().float(), (gsh < 0.1).sum().float()]))
    vals = torch.cat([torch.stack(rows).flatten()] + vec).tolist()  # единственная синхронизация шага
    tl, extra = 0.0, {}
    K = len(keys)
    for i in range(A):
        for j, k in enumerate(keys):
            v = vals[i * K + j]
            if k == "ce":
                tl += v / A
            else:
                extra[k] = extra.get(k, 0.0) + v / A
    rest = vals[A * K:]
    gn = rest[0]
    if cnt is not None:
        L = cnt.size(0)
        extra["load_max"], extra["dead"] = rest[1], int(rest[2]) / L
        extra["gload_max"], extra["gdead"] = rest[3], int(rest[4]) / L
    return gn, tl, extra, share, gsh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "..", "data", "ru110"))
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "ru110"))
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--tokens", type=float, default=3e9)
    ap.add_argument("--batch", type=int, default=None, help="по умолчанию 12, у MoE с 64+ экспертами 8")
    ap.add_argument("--accum", type=int, default=None, help="по умолчанию 16, у MoE с 64+ экспертами 24 (те же 196 608 токенов на шаг)")
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--warmup_frac", type=float, default=0.02)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--ckpt_every", type=int, default=250)
    ap.add_argument("--duty", type=float, default=None, help="записать начальное значение в <out>/duty")
    ap.add_argument("--n_expert", type=int, default=0, help=">0 → MoE: экспертов в слое (например 24)")
    ap.add_argument("--top_k", type=int, default=8, help="MoE: экспертов на токен")
    ap.add_argument("--expert_hidden", type=int, default=384, help="MoE: ширина скрытого слоя эксперта")
    ap.add_argument("--conf_head", action="store_true", help="голова уверенности")
    ap.add_argument("--aux_coef", type=float, default=0.01, help="MoE: вес штрафа Switch за неравномерную загрузку")
    ap.add_argument("--z_coef", type=float, default=0.0, help="MoE: router z-loss (ST-MoE), обычно 1e-3")
    ap.add_argument("--bias_balance", type=float, default=0.0, help="MoE: шаг балансировки без штрафа (DeepSeek-V3), обычно 1e-3")
    ap.add_argument("--aux_global", action="store_true", help="MoE: штраф Switch с долями загрузки по всему прошлому шагу, "
                    "а не по микробатчу (global-batch LBL, arXiv 2501.11873)")
    ap.add_argument("--bias_quantile", type=float, default=0.0, help="MoE: поправка по измеренному запасу, доля за шаг (например 0.2)")
    ap.add_argument("--bias_band", type=float, default=2.0, help="MoE: коридор загрузки [1/band, band], где поправка не меняется")
    ap.add_argument("--bias_center", action="store_true", help="MoE: центрировать поправку ebias после каждого шага (убирает дрейф)")
    ap.add_argument("--gate_floor", type=float, default=0.0, help="MoE: минимальный вес выбранного эксперта (например 0.15)")
    ap.add_argument("--moe_chunk", type=int, default=0, help="MoE: размер куска раскладки (0 = по умолчанию 1024)")
    ap.add_argument("--moe_cap", type=float, default=None, help="MoE: фиксированная вместимость эксперта в долях от равной, "
                    "по умолчанию 1.5 у MoE с 64+ экспертами, иначе выкл (0); назначения сверх неё отбрасываются, шаг быстрее")
    ap.add_argument("--seed", type=int, default=0, help="зерно инициализации и выборки батчей")
    ap.add_argument("--no_save", action="store_true", help="не писать ckpt.pt/model.pt (result.json пишется)")
    ap.add_argument("--final_val_seqs", type=int, default=0, help=">0 → итоговая оценка на фиксированных N "
                    "последовательностях val (eval B = 8, seed 0) → val_sub; 0 — полный val (val_full)")
    # 2026-12-13 (A6): --gpu_accum и --prefetch 2 включены по умолчанию — числа те же побитово (CPU-тесты),
    # скорость в пределах шума (sweep nosync 1.005×, prefetch 0.998×, combo 1.010×); прежний путь: --no-gpu_accum --prefetch 0
    ap.add_argument("--gpu_accum", action=argparse.BooleanOptionalAction, default=True,
                    help="копить слагаемые журнала на GPU, одна синхронизация на шаг")
    ap.add_argument("--snap_at", default="", help="шаги через запятую: сохранить веса model_step{N}.pt (например 7500)")
    ap.add_argument("--data_ram", type=int, default=1, help="1 — читать train.bin целиком в ОЗУ (np.fromfile), 0 — memmap")
    ap.add_argument("--prefetch", type=int, default=2, help="батчей наперёд (поток + pinned), 0 — выкл")
    ap.add_argument("--compile_mode", default=None, help="режим torch.compile, например reduce-overhead")
    ap.add_argument("--act_ckpt", type=int, default=0, help="первые N блоков через activation checkpointing")
    ap.add_argument("--moe_impl", default=None, choices=["bmm", "grouped", "triton"], help="реализация MoE (model.set_runtime); по умолчанию на CUDA — triton")
    ap.add_argument("--fp8", default="off", choices=["off", "attn"], help="FP8 для проекций внимания (fp8.py)")
    ap.add_argument("--sched", default="cos", choices=["cos", "wsd"], help="расписание LR")
    ap.add_argument("--decay_frac", type=float, default=0.2, help="WSD: доля шагов на спуск")
    ap.add_argument("--ema_beta", type=float, default=0.0, help=">0 → EMA весов (fp32 на CPU), например 0.99")
    ap.add_argument("--ema_every", type=int, default=10, help="EMA: снимок раз в N шагов (β_eff = β^N)")
    ap.add_argument("--ramp_frac", type=float, default=0.0, help=">0 → разгон накопления на первой доле токенов")
    ap.add_argument("--ramp_start_accum", type=int, default=1, help="разгон: накопление в начале")
    a = ap.parse_args()
    big_moe = a.n_expert >= 64  # замеры 2026-12-13 на RTX 5060 Ti: вместимость 1.5× и батч 8 — шаг в 1.67 раза быстрее
    if a.batch is None:
        a.batch = 8 if big_moe else 12
    if a.accum is None:
        a.accum = 24 if big_moe else 16
    if a.moe_cap is None:
        a.moe_cap = 1.5 if big_moe else 0.0
    os.makedirs(a.out, exist_ok=True)
    if a.duty is not None:
        open(os.path.join(a.out, "duty"), "w").write(f"{a.duty}\n")
    torch.backends.cuda.matmul.allow_tf32 = True

    train = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
    if a.data_ram:  # целиком в ОЗУ: случайные окна не зависят от вытеснения page cache (HDD ~1 с/окно)
        t0 = time.time()
        train = np.fromfile(os.path.join(a.data, "train.bin"), dtype=np.uint16)
        print(f"data_ram: train.bin {train.nbytes / 1e9:.2f} GB в ОЗУ за {time.time() - t0:.1f} с", flush=True)
    val = np.memmap(os.path.join(a.data, "val.bin"), dtype=np.uint16, mode="r")
    B, T, A = a.batch, a.block, a.accum
    tps = B * T * A
    steps = int(a.tokens // tps)
    warm = max(50, int(a.warmup_frac * steps))

    cfg = dict(CFG)
    if a.n_expert:
        cfg.update(n_expert=a.n_expert, top_k=a.top_k, expert_hidden=a.expert_hidden)
        if a.aux_coef != 0.01 or a.z_coef > 0 or a.bias_balance > 0:  # старые прогоны: cfg без этих ключей
            cfg.update(aux_coef=a.aux_coef, z_coef=a.z_coef, bias_balance=a.bias_balance)
        if a.bias_quantile > 0 or a.gate_floor > 0:
            cfg.update(aux_coef=a.aux_coef, z_coef=a.z_coef, bias_quantile=a.bias_quantile, bias_band=a.bias_band,
                       gate_floor=a.gate_floor)
        if a.aux_global:
            cfg["aux_global"] = True
        if a.bias_center:
            cfg["bias_center"] = True
        if a.moe_chunk:
            cfg["moe_chunk"] = a.moe_chunk
        if a.moe_cap > 0:
            cfg["moe_cap"] = a.moe_cap
        torch._dynamo.config.capture_scalar_outputs = True  # иначе torch.compile рвёт граф на размере группы эксперта
    if a.conf_head:
        cfg["conf_head"] = True
    torch.manual_seed(a.seed)
    m = GPTArch(ArchConfig(block_size=T, **cfg)).cuda()
    run = runtime_setup(m, a)  # флаги реализации: в cfg не пишутся
    opts = make_opt(m, "muon", a.lr, a.wd)
    base_lrs = [[g["lr"] for g in o.param_groups] for o in opts]
    rng = np.random.default_rng(a.seed)
    total = steps * tps  # разгон: обучение идёт до этого числа токенов
    tokens_seen = 0
    ck_path = os.path.join(a.out, "ckpt.pt")
    step0, t_used, ema_sd = 0, 0.0, None
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cuda", weights_only=False)
        m.load_state_dict(ck["model"])
        for o, s in zip(opts, ck["opts"]):
            o.load_state_dict(s)
        base_lrs = ck["base_lrs"]
        rng.bit_generator.state = ck["rng"]
        step0, t_used = ck["step"], ck["t_used"]
        tokens_seen = ck.get("tokens_seen", step0 * tps)  # старые чекпойнты: без разгона
        ema_sd = ck.get("ema")  # необязательный ключ: старые чекпойнты без EMA
        print(f"продолжаю с шага {step0}", flush=True)
    if not a.ramp_frac:
        tokens_seen = step0 * tps
    ema = None
    if a.ema_beta > 0:  # после загрузки: без сохранённого EMA начинаем с текущих весов
        ema = EMA(m, a.ema_beta, a.ema_every)
        if ema_sd is not None:
            ema.load_state_dict(ema_sd)
    mc = torch.compile(m) if a.compile_mode is None else torch.compile(m, mode=a.compile_mode)
    cg = a.compile_mode is not None and "reduce-overhead" in a.compile_mode
    keep = (lambda v: v.clone()) if cg else (lambda v: v)  # выходы графа CUDA перезаписываются на следующем запуске
    pf = None
    if a.prefetch > 0:
        from batcher import Prefetcher
        pf = Prefetcher(train, rng, B, T, depth=a.prefetch, device=next(m.parameters()).device)
    info = {"cfg": cfg, "lr": a.lr, "params": m.n_params(), "params_nonemb": m.n_params(True),
            "steps": steps, "tokens_per_step": tps, "train_tokens": steps * tps,
            "data_tokens": len(train), "epochs": round(steps * tps / len(train), 3)}
    if run:
        info["run"] = run  # только нестандартные флаги — у прежних прогонов запись та же
    print(json.dumps(info), flush=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    if step0 == 0:
        log.write(json.dumps(info) + "\n")

    def save(step):
        if a.no_save:
            return
        tmp = ck_path + ".tmp"
        ck = {"model": m.state_dict(), "opts": [o.state_dict() for o in opts], "base_lrs": base_lrs,
              "rng": rng.bit_generator.state if pf is None else pf.rng_state(), "step": step, "t_used": t_used,
              "cfg": cfg, "info": info}
        if a.ramp_frac:
            ck["tokens_seen"] = tokens_seen
        if ema is not None:
            ck["ema"] = ema.state_dict()
        torch.save(ck, tmp)
        os.replace(tmp, ck_path)

    snap_at = {int(x) for x in a.snap_at.split(",") if x}
    t_seg = time.time()
    step = step0
    while (tokens_seen < total) if a.ramp_frac else (step < steps):
        A = accum_at(tokens_seen, total, a.accum, a.ramp_frac, a.ramp_start_accum)
        last = (tokens_seen + B * T * A >= total) if a.ramp_frac else (step == steps - 1)
        if os.path.exists(os.path.join(a.out, "PAUSE")):
            torch.cuda.empty_cache()  # на паузе отдаём кэш видеопамяти (остаются веса и оптимизатор, ~2 ГБ)
            print("пауза", flush=True)
            while os.path.exists(os.path.join(a.out, "PAUSE")):
                time.sleep(10)
            print("продолжаю", flush=True)
        ts = time.time()
        f = lr_factor(tokens_seen / tps if a.ramp_frac else step, steps, warm, a.sched, a.decay_frac)
        for o, bl in zip(opts, base_lrs):
            for g, l0 in zip(o.param_groups, bl):
                g["lr"] = l0 * f
        tl, extra, tens, layers = 0.0, {}, {}, {}
        rows, keys = [], None  # --gpu_accum: скаляры микробатчей копятся на GPU
        for _ in range(A):
            if pf is not None:
                xy = pf.next()
            else:
                st = rng.integers(0, len(train) - T - 1, size=B)
                xy = torch.from_numpy(train[st[:, None] + np.arange(T + 1)].astype(np.int64)).cuda(non_blocking=True)
            if cg:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, parts = mc(xy[:, :-1], xy[:, 1:], parts=True)
            (loss / A).backward()
            if a.gpu_accum:
                keys = [k for k in parts if k not in ("counts", "gmass", "q")]  # "ce" первым, как в словаре
                rows.append(torch.stack([parts[k].detach().float() for k in keys]))  # stack — копия, графу не мешает
            else:
                tl += parts["ce"].item() / A  # в журнале — чистая кросс-энтропия, сравнимая с обычной моделью
            for k, v in parts.items():
                if k in ("counts", "gmass", "q"):  # тензоры (слои × эксперты) — суммируем по микробатчам
                    tens[k] = keep(v.float()) if k not in tens else tens[k] + v
                elif k != "ce" and not a.gpu_accum:
                    extra[k] = extra.get(k, 0.0) + v.item() / A
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if not a.gpu_accum:
            gn = gn.item()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        cnt = tens.get("counts")
        if a.gpu_accum:  # одна синхронизация: скаляры всех микробатчей, норма градиента, загрузка экспертов
            gn, tl, extra, share, gsh = gpu_accum_sync(m, rows, keys, gn, tens, A)
        elif cnt is not None:
            m.update_expert_bias(cnt, tens["q"] / A if "q" in tens else None)
            share = cnt / cnt.sum(-1, keepdim=True) * cnt.size(-1)  # загрузка в долях от равной (1 = поровну)
            extra["load_max"] = share.max().item()  # самый перегруженный эксперт по всем слоям
            extra["dead"] = (share < 0.1).sum().item() / cnt.size(0)  # экспертов на слой с загрузкой < 10 % от равной
            gsh = tens["gmass"] / tens["gmass"].sum(-1, keepdim=True) * cnt.size(-1)  # то же по сумме весов экспертов
            extra["gload_max"], extra["gdead"] = gsh.max().item(), (gsh < 0.1).sum().item() / cnt.size(0)
        if cnt is not None and (step % 25 == 0 or last):  # по слоям: мёртвые и самый загруженный, по выборам и по весу
            layers = {"dead_l": (share < 0.1).sum(-1).tolist(), "max_l": [round(v, 2) for v in share.amax(-1).tolist()],
                      "gdead_l": (gsh < 0.1).sum(-1).tolist(), "gmax_l": [round(v, 2) for v in gsh.amax(-1).tolist()]}
            eb = [b.mlp.ebias for b in m.blocks if b.mlp.ebias is not None]
            if eb:
                layers["eb_l"] = [round((e.max() - e.min()).item(), 2) for e in eb]  # размах поправки в слое
        if ema is not None:
            ema.update(step)
        tokens_seen += B * T * A
        if not math.isfinite(tl):
            print("NaN/inf loss — стоп", flush=True)
            log.write(json.dumps({"step": step, "diverged": True}) + "\n")
            return 1
        dt = time.time() - ts
        t_used += dt
        if step % 25 == 0 or last:
            rec = {"step": step, "loss": round(tl, 4), "gn": round(gn, 3), "lr": a.lr * f,
                   "step_s": round(dt, 2), "duty": read_duty(a.out), "gpu_h": round(t_used / 3600, 2),
                   "wall_h": round((time.time() - t_seg) / 3600, 2), **{k: round(v, 4) for k, v in extra.items()},
                   **layers}
            if a.ramp_frac:
                rec["accum"], rec["tokens"] = A, tokens_seen
            if step % a.eval_every == 0 or last:
                rec["val"] = round(val_loss(m, val, B, T, n_batches=20), 4)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        step += 1
        if step % a.ckpt_every == 0:
            save(step)
        if step in snap_at and not a.no_save:  # веса промежуточной модели (как model.pt), например недообученная на 7500 шагах
            torch.save({"model": m.state_dict(), "cfg": cfg, "info": {**info, "snap_step": step}},
                       os.path.join(a.out, f"model_step{step}.pt"))
        duty = read_duty(a.out)
        if duty < 1.0:
            time.sleep(dt * (1 / duty - 1))
    if pf is not None:
        pf.close()
    save(step)
    final = {"final": True, "gpu_h": round(t_used / 3600, 2)}
    if a.final_val_seqs > 0:  # фиксированное подмножество: одно и то же при любом батче обучения
        def vsub():
            return round(val_loss(m, val, 8, T, n_batches=a.final_val_seqs // 8, seed=0), 4)
        vkey = "val_sub"
    else:
        def vsub():
            return round(val_loss(m, val, B, T), 4)
        vkey = "val_full"
    final[vkey] = vsub()
    if ema is not None:
        ema.swap_in()
        final[vkey + "_ema"] = vsub()
        ema.swap_out()
        final["ema_s"] = round(ema.s_main, 2)  # снимки в основном потоке (накладные расходы обучения)
        final["ema_bg_s"] = round(ema.s_bg, 2)  # свёртка в фоне
        final["ema_swap_s"] = round(ema.s_swap, 2)  # подмена весов для итоговой оценки
        final["ema_n"] = ema.n
    print(json.dumps(final), flush=True)
    log.write(json.dumps(final) + "\n")
    json.dump({**info, **final}, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    if not a.no_save:
        torch.save({"model": m.state_dict(), "cfg": cfg, "info": info}, os.path.join(a.out, "model.pt"))


if __name__ == "__main__":
    sys.exit(main())
