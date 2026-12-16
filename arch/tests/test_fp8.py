"""fp8.py на CPU (эмуляция _scaled_mm в fp32): квантование против независимой таблицы на numpy,
точность раунд-трипа, FP8Linear (вперёд и назад) против fp32, convert_fp8 (что трогает, что нет),
eval и неудобные размеры — побитово как nn.Linear. Реальное ядро проверяет только проба a2_probe_fp8 (GPU).
"""
import unittest

import _tiny
import numpy as np
import torch
import torch.nn as nn

import fp8


def fp8_table(exp_bits, man_bits, bias, ieee_inf):
    """Все конечные значения формата по битам (без torch): e4m3fn — без inf, NaN только S.1111.111;
    e5m2 — как IEEE (порядок 11111 — inf/NaN)."""
    vals = []
    for e in range(2 ** exp_bits):
        for m in range(2 ** man_bits):
            if ieee_inf and e == 2 ** exp_bits - 1:
                continue
            if not ieee_inf and e == 2 ** exp_bits - 1 and m == 2 ** man_bits - 1:
                continue
            v = (m / 2 ** man_bits) * 2.0 ** (1 - bias) if e == 0 else (1 + m / 2 ** man_bits) * 2.0 ** (e - bias)
            vals += [v, -v]
    return np.unique(np.array(vals, dtype=np.float64))


TABLES = {fp8.E4M3: fp8_table(4, 3, 7, False), fp8.E5M2: fp8_table(5, 2, 15, True)}


def np_quantize(x, dtype, rowwise):
    """Эталон quantize: s = max/amax (fp32), v = clip(x·s), ближайшее значение таблицы (ничьи помечаются)."""
    x = x.astype(np.float32)
    a = np.abs(x).max(axis=-1, keepdims=True) if rowwise else np.abs(x).max()
    s = np.float32(fp8.FMAX[dtype]) / np.maximum(a, np.float32(fp8.EPS)).astype(np.float32)
    v = np.clip(x * s, -fp8.FMAX[dtype], fp8.FMAX[dtype]).astype(np.float64)
    t = TABLES[dtype]
    i = np.clip(np.searchsorted(t, v), 1, len(t) - 1)
    lo, hi = t[i - 1], t[i]
    q = np.where(v - lo <= hi - v, lo, hi)
    tie = np.isclose(v - lo, hi - v, rtol=0, atol=0)
    return q, tie


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


class TestQuantize(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(TABLES[fp8.E4M3].max(), 448.0)
        self.assertEqual(TABLES[fp8.E5M2].max(), 57344.0)
        # таблица совпадает с тем, что даёт torch при приведении самих значений
        for dt, t in TABLES.items():
            tt = torch.tensor(t, dtype=torch.float32)
            self.assertTrue(torch.equal(tt.to(dt).float(), tt), str(dt))

    def test_matches_numpy(self):
        g = np.random.default_rng(0)
        # разный масштаб строк и выбросы — как у активаций
        x = (g.standard_normal((64, 96)) * np.exp(g.uniform(-6, 6, (64, 1)))).astype(np.float32)
        x[3, 5] = 900.0
        for dt in (fp8.E4M3, fp8.E5M2):
            for rw in (False, True):
                x8, inv = fp8.quantize(torch.from_numpy(x), dt, -1 if rw else None)
                q, tie = np_quantize(x, dt, rw)
                got = x8.float().numpy().astype(np.float64)
                bad = (got != q) & ~tie
                self.assertEqual(int(bad.sum()), 0, f"{dt} rowwise={rw}: {int(bad.sum())} расхождений")
                self.assertEqual(x8.dtype, dt)
                self.assertEqual(tuple(inv.shape), (64, 1) if rw else ())

    def test_roundtrip_rel_err(self):
        g = torch.Generator().manual_seed(1)
        x = torch.randn(256, 128, generator=g) * torch.logspace(-3, 3, 128)
        for dt, lim in ((fp8.E4M3, 2.0 ** -3), (fp8.E5M2, 2.0 ** -3)):
            for dim in (None, -1):
                x8, inv = fp8.quantize(x, dt, dim)
                back = x8.float() * inv
                s = 1 / inv
                tiny = TABLES[dt][TABLES[dt] > 0].min() * 2 ** (3 if dt == fp8.E4M3 else 2)  # мин. нормальное
                inr = (x.abs() * s) >= tiny  # в нормальном диапазоне формата
                err = ((back - x).abs() / x.abs())[inr]
                self.assertLessEqual(err.max().item(), lim, f"{dt} dim={dim}")
                self.assertGreater(inr.float().mean().item(), 0.5)

    def test_zero_and_saturation(self):
        x8, inv = fp8.quantize(torch.zeros(16, 32), fp8.E4M3)
        self.assertTrue(torch.isfinite(inv).all())
        self.assertEqual(x8.float().abs().max().item(), 0.0)
        x = torch.randn(16, 32)
        x[2, 3] = -50.0
        for dt in (fp8.E4M3, fp8.E5M2):
            x8, inv = fp8.quantize(x, dt)
            self.assertEqual(x8.float()[2, 3].item(), -fp8.FMAX[dt])  # amax ровно в край формата
            self.assertTrue(torch.isfinite(x8.float()).all())

    def test_scale_stays_tensor(self):
        # масштаб — тензор на устройстве входа, не число Python (иначе синхронизация с хостом)
        _, inv = fp8.quantize(torch.randn(8, 16), fp8.E4M3)
        self.assertIsInstance(inv, torch.Tensor)
        self.assertEqual(inv.dtype, torch.float32)

    def test_supported_false_on_cpu(self):
        if torch.cuda.is_available():
            self.skipTest("есть CUDA — проверка только для CPU")
        ok, why = fp8.supported()
        self.assertFalse(ok)
        self.assertTrue(why)


class TestFP8Linear(unittest.TestCase):
    def _lin(self, rowwise, dw_fp8, K=64, N=48):
        torch.manual_seed(0)
        lin = nn.Linear(K, N, bias=False)
        ref = nn.Linear(K, N, bias=False)
        ref.weight.data.copy_(lin.weight.data)
        lin.__class__ = fp8.FP8Linear
        lin.fp8_rowwise, lin.fp8_dw = rowwise, dw_fp8
        return lin, ref

    def test_fwd_bwd_vs_fp32(self):
        g = torch.Generator().manual_seed(2)
        x0 = torch.randn(4, 32, 64, generator=g)
        gy = torch.randn(4, 32, 48, generator=g)
        for rw in (False, True):
            for dwf in (True, False):
                lin, ref = self._lin(rw, dwf)
                x, xr = x0.clone().requires_grad_(True), x0.clone().requires_grad_(True)
                y, yr = lin(x), ref(xr)
                y.backward(gy)
                yr.backward(gy)
                tag = f"rowwise={rw} dw_fp8={dwf}"
                self.assertLessEqual(rel(y, yr), 0.05, tag)
                self.assertLessEqual(rel(x.grad, xr.grad), 0.08, tag)
                self.assertLessEqual(rel(lin.weight.grad, ref.weight.grad), 0.08 if dwf else 0.02, tag)
                self.assertEqual(x.grad.dtype, x.dtype)
                self.assertEqual(lin.weight.grad.dtype, torch.float32)
                self.assertEqual(x.grad.shape, x.shape)
                self.assertFalse(torch.equal(y, yr), "FP8 путь не включился")

    def test_eval_and_odd_shapes_exact(self):
        lin, ref = self._lin(False, True)
        x = torch.randn(3, 64)  # M = 3 не кратно 16 — обычный F.linear
        self.assertTrue(torch.equal(lin(x), ref(x)))
        x = torch.randn(2, 16, 64)
        lin.eval()
        ref.eval()
        self.assertTrue(torch.equal(lin(x), ref(x)))
        lin.train()
        with torch.no_grad():
            self.assertTrue(torch.equal(lin(x), ref(x)))


class TestConvert(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(_tiny.CPU_THREADS)

    def test_convert_scope(self):
        for cfg in (_tiny.tiny_dense(), _tiny.tiny_moe(cap=1.5)):
            m = _tiny.build(cfg)
            ref = _tiny.build(cfg)
            sd0 = {k: v.clone() for k, v in m.state_dict().items()}
            ids0 = {n: id(p) for n, p in m.named_parameters()}
            hid0 = [id(p) for p in m.param_groups()[0]]
            types0 = {n: type(mod) for n, mod in m.named_modules()}
            res = fp8.convert_fp8(m)
            nl = cfg["n_layer"]
            want = [f"blocks.{i}.attn.{a}" for i in range(nl) for a in fp8.ATTN]
            self.assertEqual(sorted(res["converted"]), sorted(want))
            self.assertEqual(res["skipped"], [])
            for n, mod in m.named_modules():
                if n in want:
                    self.assertIs(type(mod), fp8.FP8Linear)
                else:
                    self.assertIs(type(mod), types0[n], f"{n} не должен меняться")
            sd1 = m.state_dict()
            self.assertEqual(list(sd1), list(sd0))
            for k in sd0:
                self.assertTrue(torch.equal(sd1[k], sd0[k]), k)
            self.assertEqual({n: id(p) for n, p in m.named_parameters()}, ids0)
            self.assertEqual([id(p) for p in m.param_groups()[0]], hid0)
            # eval-логиты побитово прежние
            x, y = _tiny.batch(1)
            with torch.no_grad():
                m.eval()
                ref.eval()
                self.assertTrue(torch.equal(m(x, all_logits=True), ref(x, all_logits=True)))
            # обучение: потеря и градиенты близки к fp32, всё конечно
            l8, g8 = _tiny.loss_and_grads(m, x, y)
            lr, gr = _tiny.loss_and_grads(ref, x, y)
            self.assertTrue(torch.isfinite(l8))
            self.assertLess(abs(l8.item() - lr.item()), 0.02 * abs(lr.item()))
            self.assertEqual(sorted(g8), sorted(gr))
            for n in g8:
                self.assertTrue(torch.isfinite(g8[n]).all(), n)
                if ".attn." in n:
                    cos = torch.nn.functional.cosine_similarity(g8[n].flatten(), gr[n].flatten(), 0).item()
                    self.assertGreater(cos, 0.99, n)

    def test_convert_errors_and_idempotent(self):
        m = _tiny.build(_tiny.tiny_dense())
        with self.assertRaises(ValueError):
            fp8.convert_fp8(m, scope="all")
        fp8.convert_fp8(m)
        res = fp8.convert_fp8(m)
        self.assertEqual(res["converted"], [])
        self.assertEqual(len(res["skipped"]), 4 * 2)


if __name__ == "__main__":
    unittest.main()
