"""
Выборка обучающих батчей наперёд: тот же порядок случайных чисел, что у прежнего цикла, сбор окон — в потоке.

Основной поток тянет starts = rng.integers(...) строго в прежнем порядке (по одному вызову на микробатч),
рабочий поток собирает окна из memmap в закреплённую (pinned) память, копирование на GPU — без ожидания.
rng_state() — состояние генератора перед первым ещё не выданным батчем: его и пишем в чекпоинт,
тогда после продолжения последовательность батчей та же.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


def draw_starts(rng, n, B, T):
    """Прежняя строка цикла: начала B окон длины T + 1."""
    return rng.integers(0, n - T - 1, size=B)


def gather(train, st, T, out=None):
    """Окна train[st + 0..T] → int64 (B, T+1); out — готовый (закреплённый) тензор."""
    w = train[st[:, None] + np.arange(T + 1)]
    if out is None:
        return torch.from_numpy(w.astype(np.int64))
    np.copyto(out.numpy(), w, casting="unsafe")
    return out


def inline_batch(train, rng, B, T, device):
    """Ровно прежний способ (без потока) — эталон для тестов."""
    st = draw_starts(rng, len(train), B, T)
    return torch.from_numpy(train[st[:, None] + np.arange(T + 1)].astype(np.int64)).to(device, non_blocking=True)


class Prefetcher:
    """depth батчей наперёд. next() → тензор (B, T+1) int64 на device."""

    def __init__(self, train, rng, B, T, depth=2, device="cuda"):
        assert depth >= 1
        self.train, self.rng, self.B, self.T, self.depth = train, rng, B, T, depth
        self.device = torch.device(device)
        self.pin = self.device.type == "cuda" and torch.cuda.is_available()
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="prefetch")
        self.q = deque()  # (состояние rng перед выборкой, future)
        for _ in range(depth):
            self._push()

    def _push(self):
        state = self.rng.bit_generator.state
        st = draw_starts(self.rng, len(self.train), self.B, self.T)
        self.q.append((state, self.pool.submit(self._work, st)))

    def _work(self, st):
        # закреплённый буфер из кэширующего аллокатора: повторно он выдаётся только после завершения копирования
        out = torch.empty((self.B, self.T + 1), dtype=torch.int64, pin_memory=self.pin)
        return gather(self.train, st, self.T, out)

    def next(self):
        _, fut = self.q.popleft()
        self._push()
        return fut.result().to(self.device, non_blocking=self.pin)

    def rng_state(self):
        """Состояние rng перед первым невыданным батчем (для чекпоинта)."""
        return self.q[0][0] if self.q else self.rng.bit_generator.state

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
