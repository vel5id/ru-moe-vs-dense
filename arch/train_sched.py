"""
Расписания обучения как чистые функции (тестируются отдельно от цикла) и EMA весов.

  lr_factor(step, steps, warm, kind, decay_frac) — множитель LR: "cos" — прежняя формула train_ru110 побитово,
      "wsd" — разгон, плато 1.0, линейный спуск до 0.1 на последней доле decay_frac шагов;
  accum_at(tokens_seen, total, A, frac, start) — накопление на шаге при разгоне батча по токенам;
  EMA — fp32-копия весов на CPU (pinned, копирование без ожидания, свёртка в фоновом потоке).
"""
import math
import threading
import time

import torch

FLOOR = 0.1  # нижний уровень LR (как в прежнем косинусе)


def lr_factor(step, steps, warm, kind="cos", decay_frac=0.2):
    """Множитель LR на шаге step (может быть дробным — при разгоне батча шаг считается по токенам)."""
    if step < warm:
        return step / warm
    if kind == "cos":  # ровно прежняя строка из train_ru110.py
        return 0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
    if kind == "wsd":
        d0 = wsd_decay_start(steps, warm, decay_frac)
        if step < d0:
            return 1.0
        return FLOOR + (1 - FLOOR) * max(0.0, steps - step) / max(1, steps - d0)
    raise ValueError(f"lr_factor: неизвестное расписание {kind!r}")


def wsd_decay_start(steps, warm, decay_frac):
    """Шаг начала спуска WSD: последние decay_frac шагов, но не раньше конца разгона."""
    return max(warm, steps - max(1, int(round(decay_frac * steps))))


def accum_at(tokens_seen, total, A, frac=0.0, start=1):
    """Накопление (микробатчей на шаг) при разгоне: линейно от start до A за первые frac·total токенов.
    frac = 0 → всегда A (разгон выключен)."""
    if frac <= 0 or tokens_seen >= frac * total:
        return A
    a = start + (A - start) * tokens_seen / (frac * total)
    return max(start, min(A, int(a)))


class EMA:
    """Скользящее среднее параметров: shadow ← β_eff·shadow + (1 − β_eff)·w, β_eff = β^every, раз в every шагов.

    Начало с нуля и поправка смещения (как в Adam): среднее = shadow / (1 − β_eff^n). Без неё в коротком прогоне
    в среднем остаётся заметная доля случайной инициализации (замер a3_smoke: 3 снимка — val 12.07 против 7.59).

    Обучение не трогает: веса только читаются (копия на CPU без ожидания), свёртка — в фоновом потоке.
    Снимок шага k складывается в shadow позже (не позже следующего update/flush) — набор снимков тот же.
    Буферы (ebias и т. п.) не усредняются: при оценке берутся текущие."""

    def __init__(self, model, beta, every=10):
        self.beta_eff = beta ** every
        self.every = every
        self.params = [(n, p) for n, p in model.named_parameters()]
        cuda = any(p.is_cuda for _, p in self.params)
        self.pin = cuda and torch.cuda.is_available()
        self.shadow = {n: torch.zeros(p.shape, dtype=torch.float32) for n, p in self.params}
        # промежуточный буфер в типе параметра: точный снимок, он же — резерв весов при оценке
        self.stage = {n: torch.empty(p.shape, dtype=p.dtype, pin_memory=self.pin) for n, p in self.params}
        self.n = 0  # сложено снимков
        self.s_main = 0.0  # секунд в основном потоке на снимки (то, что стоит обучению)
        self.s_swap = 0.0  # секунд на подмену весов при оценке
        self.s_bg = 0.0  # секунд свёртки в фоне
        self._th = None
        self._ev = None

    def _fold(self):
        t = time.perf_counter()
        if self._ev is not None:
            self._ev.synchronize()
        b = self.beta_eff
        for n, _ in self.params:
            self.shadow[n].mul_(b).add_(self.stage[n].float(), alpha=1 - b)
        self.n += 1
        self.s_bg += time.perf_counter() - t

    def _join(self):
        if self._th is not None:
            self._th.join()
            self._th = None

    def update(self, step):
        """Вызов после шага оптимизатора step (0-based): снимок раз в every шагов."""
        if (step + 1) % self.every:
            return
        t = time.perf_counter()
        self._join()  # прошлая свёртка закончена — буфер свободен
        with torch.no_grad():
            for n, p in self.params:
                self.stage[n].copy_(p.detach(), non_blocking=self.pin)
        self._ev = None
        if self.pin:
            self._ev = torch.cuda.Event()
            self._ev.record()
        self._th = threading.Thread(target=self._fold, daemon=True)
        self._th.start()
        self.s_main += time.perf_counter() - t

    def flush(self):
        t = time.perf_counter()
        self._join()
        self.s_main += time.perf_counter() - t

    def average(self, n):
        """Среднее с поправкой смещения (fp32, CPU); до первого снимка — None."""
        if self.n == 0:
            return None
        return self.shadow[n] / (1 - self.beta_eff ** self.n)

    @torch.no_grad()
    def swap_in(self):
        """Веса модели → резерв (stage), среднее → модель. Вернуть — swap_out() (побитово)."""
        self.flush()
        t = time.perf_counter()
        for n, p in self.params:
            self.stage[n].copy_(p.detach())
            if self.n:
                p.copy_(self.average(n))
        self.s_swap += time.perf_counter() - t

    @torch.no_grad()
    def swap_out(self):
        t = time.perf_counter()
        for n, p in self.params:
            p.copy_(self.stage[n])
        self.s_swap += time.perf_counter() - t

    def state_dict(self):
        self.flush()
        return {"shadow": self.shadow, "n": self.n, "beta_eff": self.beta_eff, "every": self.every}

    def load_state_dict(self, sd):
        for n, _ in self.params:
            self.shadow[n].copy_(sd["shadow"][n])
        self.n = sd["n"]
