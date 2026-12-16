"""Обёртка GPTArch под интерфейс nanoGPT GPT (для scripts/eval_*.py): model(idx) -> (logits последней позиции, None)."""
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_arch import ArchConfig, BatchDecoder, GPTArch, GraphDecoder, inference_bf16  # noqa: E402


class ArchAsGPT(nn.Module):
    def __init__(self, m: GPTArch):
        super().__init__()
        self.m = m
        self.config = SimpleNamespace(block_size=m.c.block_size, vocab_size=m.c.vocab_size)

    def forward(self, idx, targets=None):
        return self.m(idx), None

    def full_logits(self, idx):
        return self.m(idx, all_logits=True)


def load_arch(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = GPTArch(ArchConfig(block_size=1024, **ck["cfg"]))
    m.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()})
    return ArchAsGPT(m).eval().to(device)


class CachedLM:
    """Пошаговая генерация: next() → логиты следующего токена (float), push(tok) — принять токен.
    use_cache: "graph" (по умолчанию на GPU) — KV-кэш + шаг в CUDA graph; True — KV-кэш без графа;
    False — по-старому, каждый шаг заново по последним block_size токенам (для сравнения).
    Если промпт + max_new не влезают в контекст, тоже по-старому: сдвигать окно кэша с RoPE нельзя."""

    def __init__(self, m, ids, max_new, dev, use_cache="graph"):
        self.g = m.m if isinstance(m, ArchAsGPT) else m
        self.dev, self.bs = dev, self.g.c.block_size
        self.ids, self.new = list(ids), list(ids)
        fits = use_cache and len(self.ids) + max_new <= self.bs
        self.dec = self.cache = None
        self.started = False
        if fits and use_cache == "graph" and str(dev).startswith("cuda"):
            if getattr(self.g, "_graph_dec", None) is None:  # граф записывается один раз на модель
                self.g._graph_dec = GraphDecoder(self.g)
            self.dec = self.g._graph_dec
        elif fits:
            self.cache = self.g.new_cache()

    @torch.no_grad()
    def next(self):
        if self.dec is not None:
            first, self.started = not self.started, True
            return self.dec.prefill(self.new) if first else self.dec.decode(self.new[0])
        with torch.autocast(self.dev, dtype=torch.bfloat16):
            if self.cache is not None:
                lg = self.g.step(torch.tensor(self.new, device=self.dev)[None], self.cache)[0]
            else:
                lg = self.g(torch.tensor(self.ids[-self.bs:], device=self.dev)[None])[0, -1]
        return lg.float()

    def push(self, tok):
        self.ids.append(tok)
        self.new = [tok]


@torch.no_grad()
def generate_batch(m, prompts, stop, n, greedy=True, temp=0.7, top_k=50, rep=1.2, batch=64):
    """Генерация для списка промптов батчами по batch строк (BatchDecoder: KV-кэш + шаг в CUDA graph).
    Выбор токена — на GPU (argmax или top-k с температурой и штрафом за повторы, как в eval_chat_ru.generate);
    с CPU синхронизируемся раз в 16 шагов, чтобы закончить, когда все строки остановились.
    → [(токены ответа без стоп-токена, остановилась ли сама)] в порядке prompts. Строка, которой не хватает
    контекста (len(промпт) + n > block_size), обрывается на краю контекста с флагом False."""
    g = m.m if isinstance(m, ArchAsGPT) else m
    dev = next(g.parameters()).device
    if dev.type == "cuda":
        inference_bf16(g)
        g.set_runtime(moe_impl="triton")  # без потерь, та же математика; шаг при B=64 ~2.6× быстрее bmm (prof_decode)
    B = max(1, min(batch, len(prompts)))
    # буфер KV — сколько нужно (с шагом 64), а не весь контекст: внимание каждого шага читает его целиком
    need = min(g.c.block_size, -(-(max(len(p) for p in prompts) + n + 1) // 64) * 64)
    dec = getattr(g, "_batch_dec", None)
    if dec is None or dec.B != B or dec.cache.max_len != need:
        dec = g._batch_dec = None  # освободить старые буферы и граф до выделения новых
        dec = g._batch_dec = BatchDecoder(g, B, need)
    L = dec.cache.max_len
    stop_t = torch.tensor(sorted(stop), device=dev)
    res = []
    for s in range(0, len(prompts), B):
        part = list(prompts[s:s + B])
        real = len(part)
        part += [part[0]] * (B - real)  # хвост последнего батча — копии, результаты отбрасываются
        budget = torch.tensor([min(n, L - 1 - len(p)) for p in part], device=dev)
        lg = dec.prefill(part)
        out = torch.zeros(B, n, dtype=torch.long, device=dev)
        length = torch.zeros(B, dtype=torch.long, device=dev)
        done = budget <= 0
        stopped = torch.zeros(B, dtype=torch.bool, device=dev)
        seen = None if greedy or rep == 1 else torch.zeros_like(lg, dtype=torch.bool)
        for t in range(n):
            if greedy:
                nx = lg.argmax(-1)
            else:
                if seen is not None:
                    lg = torch.where(seen, torch.where(lg > 0, lg / rep, lg * rep), lg)
                v, i = (lg / temp).topk(top_k, dim=-1)
                nx = i.gather(-1, torch.multinomial(v.softmax(-1), 1)).squeeze(-1)
            hit = torch.isin(nx, stop_t) & ~done
            stopped |= hit
            done |= hit
            out[:, t] = nx
            length += (~done).long()
            done |= length >= budget
            if t == n - 1 or (t % 16 == 15 and bool(done.all())):
                break
            if seen is not None:
                seen[dec.cache.rows, nx] = True
            lg = dec.decode(nx)
        out, length, stopped = out[:real].tolist(), length[:real].tolist(), stopped[:real].tolist()
        res += [(o[:k], st) for o, k, st in zip(out, length, stopped)]
    return res
