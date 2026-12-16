"""Квантизация весов экспертов MoE только для генерации (веса в int8/int4, расчёт в bf16).

Q8: симметрично, шкала на выходной канал эксперта: w[e, n, :] ≈ q[e, n, :] · s[e, n], q ∈ [-127, 127].
Q4: симметрично, группы по G вдоль входа: w[e, n, g·G:(g+1)·G] ≈ q · s[e, n, g], q ∈ [-7, 7]; два значения в байте.
Квантуются только эксперты (fc и proj всех MoE-слоёв): это ~90 % весов модели. Внимание, роутер, эмбеддинг и
голова остаются в bf16.

fake_quant_experts(g, mode) — подменить веса на квантованные-и-восстановленные (bf16): оценка качества без
новых ядер. pack_experts_q8(g) — хранить экспертов в int8 + шкалы (ядро moe_triton с QW, режим генерации; Q4 — только
симуляция: по качеству он не прошёл).
"""
import torch

from model_arch import MoE


def q8(w):
    """w (E, n, k) → q int8 (E, n, k), s fp32 (E, n)."""
    s = w.float().abs().amax(-1).clamp_min(1e-8) / 127
    return (w.float() / s[..., None]).round_().clamp_(-127, 127).to(torch.int8), s


def q4(w, G=64):
    """w (E, n, k), k % G == 0 → q int8 со значениями [-7, 7] (E, n, k), s fp32 (E, n, k/G)."""
    E, n, k = w.shape
    wg = w.float().view(E, n, k // G, G)
    s = wg.abs().amax(-1).clamp_min(1e-8) / 7
    return (wg / s[..., None]).round_().clamp_(-7, 7).to(torch.int8).view(E, n, k), s


def dq(q, s, G=None):
    if G is None:
        return q.float() * s[..., None]
    E, n, k = q.shape
    return (q.float().view(E, n, k // G, G) * s[..., None]).view(E, n, k)


def _expert_views(m: MoE):
    """→ (fc как (E, h, d), proj как (E, d, h)) — выходной канал по оси 1, вход по оси 2."""
    E, h, d = m.E, m.h, m.d
    return m.fc.weight.data.view(E, h, d), m.proj.weight.data.view(d, E, h).permute(1, 0, 2)


@torch.no_grad()
def fake_quant_experts(g, mode, G=64):
    """mode: q8 | q4. Веса экспертов заменяются на dq(q(w)) в их текущем dtype."""
    for b in g.blocks:
        if not b.moe:
            continue
        m = b.mlp
        for w in _expert_views(m):
            r = dq(*q8(w)) if mode == "q8" else dq(*q4(w, G), G)
            w.copy_(r.to(w.dtype))
    return g


@torch.no_grad()
def pack_experts_q8(g):
    """Эксперты всех MoE-слоёв → int8 + шкалы на выходной канал (MoE.q8, путь triton; только генерация).
    Исходные fc/proj остаются на месте (нужны пути без triton и обратному квантованию не подлежат)."""
    for b in g.blocks:
        if b.moe:
            m = b.mlp
            w1, w2 = _expert_views(m)
            (q1, s1), (q2, s2) = q8(w1), q8(w2)
            m.q8 = (q1.contiguous(), s1.contiguous(), q2.contiguous(), s2.contiguous())
            g._batch_dec = g._graph_dec = None  # записанные графы ссылаются на старые веса
    return g
