"""Общие крошечные конфигурации и помощники для CPU-тестов (fp32, без GPU).

Код модели берётся из каталога-родителя tests/ (снимок или overlay), эталон «как было» — из orig_code.
"""
import importlib.util
import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE not in sys.path:
    sys.path.append(CODE)  # PYTHONPATH (overlay) имеет приоритет

import torch  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ARCH_RUNS = os.environ.get("ARCH_RUNS", os.path.join(ROOT, "arch", "runs"))
ORIG_CODE = os.path.join(ARCH_RUNS, "opt_workflow", "orig_code")  # копия arch/*.py до начала оптимизаций
DATA = os.path.join(ROOT, "data", "ru110_clean")
REF_LOGITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_logits.pt")
# контрольные модели для обратной совместимости (только чтение)
BACKCOMPAT = {"moe110": os.path.join(ARCH_RUNS, "moe110", "model.pt"),
              "ru110": os.path.join(ARCH_RUNS, "ru110", "ckpt.pt")}
CPU_THREADS = 4  # фиксировано: от числа потоков зависит порядок сложений на CPU

VOCAB, T = 256, 32


def tiny_dense(**kw):
    """Плотная modern-модель: 2 слоя, d = 64."""
    c = dict(vocab_size=VOCAB, block_size=T, n_layer=2, n_head=4, n_kv_head=4, n_embd=64, modern=True)
    c.update(kw)
    return c


def tiny_moe(cap=0.0, **kw):
    """MoE как боевой рецепт в миниатюре: E = 8, k = 2, d = 64, h = 32, cap (0 = без потерь), bias_quantile, conf_head."""
    c = tiny_dense(n_expert=8, top_k=2, expert_hidden=32, aux_coef=0.0, z_coef=1e-3, bias_quantile=0.2,
                   gate_floor=0.15, bias_band=1.5, moe_chunk=16, moe_cap=cap, conf_head=True)
    c.update(kw)
    return c


def build(cfg, seed=0, mod=None):
    """GPTArch(cfg) с фиксированным зерном; mod — модуль model_arch (по умолчанию из текущего кода)."""
    if mod is None:
        import model_arch as mod
    torch.manual_seed(seed)
    return mod.GPTArch(mod.ArchConfig(**cfg))


def batch(seed=0, B=2, t=T, vocab=VOCAB):
    g = torch.Generator().manual_seed(seed)
    xy = torch.randint(0, vocab, (B, t + 1), generator=g)
    return xy[:, :-1], xy[:, 1:]


def load_orig(name="model_arch"):
    """Модуль из orig_code под отдельным именем (orig_<name>), не мешая текущему коду."""
    key = "orig_" + name
    path = os.path.join(ORIG_CODE, name + ".py")
    if not os.path.exists(path):  # снимка нет (например, в публичном репозитории) — сравнение «как было» пропускается
        import unittest
        raise unittest.SkipTest(f"нет {path}")
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[key] = m
    spec.loader.exec_module(m)
    return m


def loss_and_grads(m, x, y):
    """Режим train: (loss, {имя: градиент}) — для побитовых сравнений."""
    m.train()
    m.zero_grad(set_to_none=True)
    loss = m(x, y)
    loss.backward()
    return loss.detach(), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


def backcompat_input():
    """Фиксированный вход: первые 64 токена val.bin (int64, 1×64)."""
    import numpy as np
    v = np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")
    return torch.from_numpy(v[:64].astype(np.int64))[None]


@torch.no_grad()
def backcompat_logits(path, idx):
    """Загрузка как в arch_adapter.load_arch (строго, CPU, eval, fp32) → логиты всех позиций (1, 64, V)."""
    from arch_adapter import load_arch
    torch.set_num_threads(CPU_THREADS)
    m = load_arch(path, "cpu").float()
    return m.full_logits(idx).float()
