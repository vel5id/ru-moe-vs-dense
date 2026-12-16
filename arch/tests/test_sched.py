"""train_sched: расписание LR (cos побитово как прежняя строка, форма WSD), разгон накопления, EMA (CPU, fp32)."""
import math
import unittest

import _tiny  # noqa: F401  (путь к коду)
import torch
from train_sched import EMA, accum_at, lr_factor, wsd_decay_start


def old_f(step, steps, warm):  # прежняя строка из train_ru110.py, дословно
    return step / warm if step < warm else 0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))


class TestLR(unittest.TestCase):
    def test_cos_exact(self):
        for steps in (400, 15000):
            warm = max(50, int(0.02 * steps))
            for s in range(steps + 1):
                self.assertEqual(lr_factor(s, steps, warm, "cos"), old_f(s, steps, warm), (steps, s))
        self.assertEqual(lr_factor(7, 400, 50), old_f(7, 400, 50))  # значения по умолчанию = cos

    def test_wsd_shape(self):
        for steps, frac in ((400, 0.2), (15000, 0.2), (400, 0.1), (1000, 0.5)):
            warm = max(50, int(0.02 * steps))
            f = [lr_factor(s, steps, warm, "wsd", frac) for s in range(steps + 1)]
            d0 = wsd_decay_start(steps, warm, frac)
            self.assertEqual(d0, steps - int(round(frac * steps)))
            for s in range(warm):
                self.assertEqual(f[s], old_f(s, steps, warm))  # разгон тот же
            self.assertTrue(all(v == 1.0 for v in f[warm:d0 + 1]))  # плато
            dec = f[d0:]
            self.assertTrue(all(x > y for x, y in zip(dec, dec[1:])))  # спуск строго вниз
            self.assertAlmostEqual(f[steps], 0.1, places=12)  # кончается на полу 0.1
            self.assertGreater(f[steps - 1], 0.1)
            jump = max(abs(x - y) for x, y in zip(f, f[1:]))
            self.assertLessEqual(jump, max(1 / warm, 0.9 / (steps - d0)) + 1e-12)  # непрерывность: без скачков
        with self.assertRaises(ValueError):
            lr_factor(100, 400, 50, "nope")

    def test_fractional_step(self):  # при разгоне батча шаг дробный
        self.assertEqual(lr_factor(10.5, 400, 50, "cos"), old_f(10.5, 400, 50))
        self.assertTrue(0.1 < lr_factor(390.5, 400, 50, "wsd") < 1.0)


class TestRamp(unittest.TestCase):
    def test_off(self):
        for t in (0, 10, 10**6, 10**9):
            self.assertEqual(accum_at(t, 10**9, 24, 0.0, 1), 24)

    def simulate(self, total, A, frac, start, tok):
        seen, acc = 0, []
        while seen < total:
            a = accum_at(seen, total, A, frac, start)
            acc.append(a)
            seen += tok * a
        return seen, acc

    def test_on(self):
        for total, A, frac, start in ((400 * 16384, 2, 0.2, 1), (3e9, 24, 0.1, 4), (3e9, 24, 0.3, 1)):
            tok = 8 * 1024
            seen, acc = self.simulate(total, A, frac, start, tok)
            self.assertEqual(acc[0], start)
            self.assertEqual(acc[-1], A)
            self.assertTrue(all(x <= y for x, y in zip(acc, acc[1:])), "накопление не убывает")
            self.assertGreaterEqual(seen, total)
            self.assertLess(seen - total, tok * A)  # итого токенов = --tokens с точностью до одного шага
            off_seen, off = self.simulate(total, A, 0.0, start, tok)
            self.assertEqual(set(off), {A})
            self.assertGreater(len(acc), len(off))  # шагов больше, токенов столько же


class TestEMA(unittest.TestCase):
    def model(self):
        torch.manual_seed(0)
        return torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))

    def test_closed_form_and_swap(self):
        m = self.model()
        beta, every = 0.9, 3
        ema = EMA(m, beta, every)
        b = beta ** every
        ref = {n: torch.zeros(p.shape, dtype=torch.float64) for n, p in m.named_parameters()}
        g = torch.Generator().manual_seed(1)
        for step in range(20):
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(torch.randn(p.shape, generator=g) * 0.1)
            ema.update(step)
            if (step + 1) % every == 0:
                for n, p in m.named_parameters():
                    ref[n] = b * ref[n] + (1 - b) * p.detach().double()
        ema.flush()
        self.assertEqual(ema.n, 20 // every)
        corr = 1 - b ** ema.n  # поправка смещения: начальные веса в среднее не входят
        for n in ref:
            self.assertLessEqual((ema.average(n).double() - ref[n] / corr).abs().max().item(), 1e-6, n)
        before = {n: p.detach().clone() for n, p in m.named_parameters()}
        ema.swap_in()
        for n, p in m.named_parameters():
            self.assertTrue(torch.equal(p.detach(), ema.average(n)))
        ema.swap_out()
        for n, p in m.named_parameters():
            self.assertTrue(torch.equal(p.detach(), before[n]), "веса после оценки с EMA вернулись побитово")

    def test_first_snapshot_is_weights(self):  # одно усреднение = сами веса снимка (нет следа инициализации)
        m = self.model()
        ema = EMA(m, 0.99, 1)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(1.0)
        ema.update(0)
        ema.flush()
        for n, p in m.named_parameters():
            self.assertLessEqual((ema.average(n) - p.detach()).abs().max().item(), 1e-6)
        self.assertIsNone(EMA(self.model(), 0.99, 1).average("0.weight"))

    def test_state_roundtrip(self):
        m = self.model()
        e1 = EMA(m, 0.99, 2)
        for s in range(6):
            with torch.no_grad():
                for p in m.parameters():
                    p.mul_(1.01)
            e1.update(s)
        sd = e1.state_dict()
        e2 = EMA(self.model(), 0.99, 2)
        e2.load_state_dict(sd)
        self.assertEqual(e2.n, 3)
        for n in sd["shadow"]:
            self.assertTrue(torch.equal(e2.shadow[n], e1.shadow[n]))


if __name__ == "__main__":
    unittest.main()
