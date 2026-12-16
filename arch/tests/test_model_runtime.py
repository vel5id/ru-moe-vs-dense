"""A1: настройки времени выполнения model_arch (set_runtime) — CPU, fp32.

- выключено (bmm, act_ckpt 0) = как было, побитово (сверка с orig_code); cfg и state_dict не меняются;
- _gmm_ref (эталон grouped_mm) против умножения по группам, пустые группы, хвост после offs[-1];
- путь grouped == куски bmm без потерь (п. 2 §9): выход ≤ 1e-5, градиенты отн. ≤ 1e-5, counts/q/aux;
- act_ckpt = n_layer против 0 (п. 3 §9): loss, градиенты, counts, q — allclose(atol 1e-6, rtol 0),
  включая подложенные равенства ключей в forward_cap (нулевой роутер → все веса равны, массовые отбрасывания).
"""
import unittest

import _tiny
import torch

import model_arch


def run(m, x, y):
    """train: loss, слагаемые (counts, q, …) и градиенты всех параметров."""
    m.train()
    m.zero_grad(set_to_none=True)
    loss, info = m(x, y, parts=True)
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
    return loss.detach(), info, grads


def maxabs(a, b):
    return (a - b).abs().max().item()


def relerr(a, b):
    return ((a - b).norm() / b.norm().clamp(min=1e-30)).item()


class Base(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(_tiny.CPU_THREADS)


class TestFlagsOff(Base):
    def test_explicit_defaults_bitwise(self):
        """set_runtime(bmm, 0) ничего не меняет: логиты, loss, градиенты побитово как в orig_code."""
        orig = _tiny.load_orig()
        x, y = _tiny.batch(2)
        for cfg in (_tiny.tiny_dense(), _tiny.tiny_moe(cap=0.0), _tiny.tiny_moe(cap=1.5)):
            m, o = _tiny.build(cfg), _tiny.build(cfg, mod=orig)
            m.set_runtime(moe_impl="grouped", act_ckpt=2)
            self.assertEqual(m.set_runtime(moe_impl="bmm", act_ckpt=0), {"moe_impl": "bmm", "act_ckpt": 0})
            ln, gn = _tiny.loss_and_grads(m, x, y)
            lo, go = _tiny.loss_and_grads(o, x, y)
            self.assertTrue(torch.equal(ln, lo))
            for n in go:
                self.assertTrue(torch.equal(gn[n], go[n]), n)

    def test_not_in_cfg_or_state_dict(self):
        m = _tiny.build(_tiny.tiny_moe(cap=1.5))
        keys, cfg = list(m.state_dict()), dict(vars(m.c))
        m.set_runtime(moe_impl="grouped", act_ckpt=1)
        self.assertEqual(list(m.state_dict()), keys)
        self.assertEqual(dict(vars(m.c)), cfg)
        self.assertEqual(m.blocks[0].mlp.impl, "grouped")
        self.assertTrue(m.blocks[0].mlp.stable)
        self.assertFalse(m.blocks[1].mlp.stable)
        # другой экземпляр не задет (атрибуты класса — значения по умолчанию)
        m2 = _tiny.build(_tiny.tiny_moe(cap=1.5))
        self.assertEqual((m2.blocks[0].mlp.impl, m2.act_ckpt, m2.blocks[0].mlp.stable), ("bmm", 0, False))

    def test_validation(self):
        m = _tiny.build(_tiny.tiny_moe())
        with self.assertRaises(ValueError):
            m.set_runtime(moe_impl="cutlass")
        with self.assertRaises(ValueError):
            m.set_runtime(act_ckpt=3)
        with self.assertRaises(ValueError):
            m.set_runtime(act_ckpt=-1)
        self.assertEqual(m.set_runtime(), {"moe_impl": "bmm", "act_ckpt": 0})


class TestGmmRef(Base):
    def test_matches_loop(self):
        g = torch.Generator().manual_seed(0)
        a = torch.randn(50, 16, generator=g)
        b = torch.randn(5, 16, 24, generator=g)
        offs = torch.tensor([7, 7, 20, 33, 45], dtype=torch.int32)  # пустая группа, хвост 45..50
        out = model_arch._gmm_ref(a, b, offs)
        bounds = [0, 7, 7, 20, 33, 45]
        for gi in range(5):
            s, e = bounds[gi], bounds[gi + 1]
            self.assertTrue(torch.equal(out[s:e], a[s:e] @ b[gi]))
        self.assertTrue(torch.equal(out[45:], torch.zeros(5, 24)))

    def test_matches_torch_grouped_mm_cpu(self):
        """Тот же смысл offs и раскладки, что у torch._grouped_mm (CPU-ядро, bf16), включая транспонированный b."""
        if not hasattr(torch, "_grouped_mm"):
            self.skipTest("нет torch._grouped_mm")
        g = torch.Generator().manual_seed(1)
        a = torch.randn(40, 16, generator=g).bfloat16()
        w = torch.randn(4, 24, 16, generator=g).bfloat16()  # как fc: (E, h, d) → b = w.transpose(1, 2)
        offs = torch.tensor([5, 5, 23, 40], dtype=torch.int32)
        try:
            got = torch._grouped_mm(a, w.transpose(1, 2), offs=offs)
        except RuntimeError as e:
            self.skipTest(f"CPU-ядра нет: {e}")
        ref = model_arch._gmm_ref(a.float(), w.transpose(1, 2).float(), offs)
        self.assertLessEqual(maxabs(got.float(), ref), 0.05 * ref.abs().max().item())


class TestGMMFunction(Base):
    """_GMM (путь CUDA) на CPU-ядре torch._grouped_mm в bf16: прямой и обратный проход против _gmm_ref в fp32,
    раскладки весов как в MoE (fc — транспонированный вид, proj — permute), пустые группы."""

    def setUp(self):
        super().setUp()
        try:
            torch._grouped_mm(torch.zeros(16, 16, dtype=torch.bfloat16), torch.zeros(2, 16, 16, dtype=torch.bfloat16),
                              offs=torch.tensor([8, 16], dtype=torch.int32))
        except (RuntimeError, AttributeError) as e:
            self.skipTest(f"нет CPU-ядра grouped_mm: {e}")

    def _check(self, a32, w32, view):
        offs = torch.tensor([10, 10, 37, 64], dtype=torch.int32)
        a = a32.bfloat16().float().requires_grad_(True)  # входы уже на сетке bf16: сравниваем только умножение
        w = w32.bfloat16().float().requires_grad_(True)
        out = model_arch._GMM.apply(a, view(w), offs)
        self.assertEqual(out.dtype, torch.bfloat16)
        g = torch.randn(out.shape, generator=torch.Generator().manual_seed(9))
        (out.float() * g).sum().backward()
        ar, wr = a.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
        ref = model_arch._gmm_ref(ar, view(wr), offs)
        (ref * g.bfloat16().float()).sum().backward()
        self.assertLessEqual(relerr(out.float(), ref), 1e-2)
        self.assertEqual(a.grad.dtype, torch.float32)
        self.assertLessEqual(relerr(a.grad, ar.grad), 2e-2)
        self.assertLessEqual(relerr(w.grad, wr.grad), 2e-2)
        self.assertTrue(torch.equal(w.grad.view(4, -1)[1], torch.zeros_like(w.grad.view(4, -1)[1]))
                        if view is self.fc else True)

    @staticmethod
    def fc(w):
        return w.view(4, 24, 16).transpose(1, 2)  # (E, h, d) → b (E, d, h)

    @staticmethod
    def proj(w):
        return w.view(16, 4, 24).permute(1, 2, 0)  # (d, E·h) → b (E, h, d)

    def test_fc_layout(self):
        g = torch.Generator().manual_seed(10)
        self._check(torch.randn(64, 16, generator=g), torch.randn(4 * 24, 16, generator=g), self.fc)

    def test_proj_layout(self):
        g = torch.Generator().manual_seed(11)
        self._check(torch.randn(64, 24, generator=g), torch.randn(16, 4 * 24, generator=g), self.proj)

    def test_moe_through_gmm_function(self):
        """Слой MoE с gmm = _GMM (bf16 внутри) против кусков bmm в fp32: loss и косинус градиентов."""
        cfg = _tiny.tiny_moe(cap=0.0, n_layer=1)
        x, y = _tiny.batch(12)
        a, b = _tiny.build(cfg), _tiny.build(cfg)
        b.set_runtime(moe_impl="grouped")
        real = model_arch.gmm
        model_arch.gmm = lambda u, v, o: model_arch._GMM.apply(u, v, o).to(u.dtype)
        try:
            la, _, ga = run(a, x, y)
            lb, _, gb = run(b, x, y)
        finally:
            model_arch.gmm = real
        self.assertLessEqual(maxabs(la, lb), 1e-2)
        for n in ga:
            c = torch.nn.functional.cosine_similarity(ga[n].flatten(), gb[n].flatten(), dim=0).item()
            self.assertGreaterEqual(c, 0.999, n)


class TestGrouped(Base):
    """п. 2: путь grouped (на CPU — _gmm_ref) против кусков bmm без потерь, крошечная MoE."""

    def _pair(self, cfg):
        a, b = _tiny.build(cfg), _tiny.build(cfg)
        b.set_runtime(moe_impl="grouped")
        return a, b

    def _check_train(self, cfg):
        x, y = _tiny.batch(3)
        a, b = self._pair(cfg)
        la, ia, ga = run(a, x, y)
        lb, ib, gb = run(b, x, y)
        self.assertLessEqual(maxabs(la, lb), 1e-5)
        self.assertTrue(torch.equal(ia["counts"], ib["counts"]))
        if "q" in ia:
            self.assertTrue(torch.equal(ia["q"], ib["q"]))
        self.assertLessEqual(maxabs(ia["aux"], ib["aux"]), 1e-6)
        self.assertEqual(sorted(ga), sorted(gb))
        worst = max(relerr(gb[n], ga[n]) for n in ga)
        self.assertLessEqual(worst, 1e-5, f"градиенты: отн. ошибка {worst:.2e}")
        # выход слоя MoE напрямую
        moe_a, moe_b = a.blocks[0].mlp, b.blocks[0].mlp
        h = torch.randn(2, _tiny.T, cfg["n_embd"], generator=torch.Generator().manual_seed(4))
        self.assertLessEqual(maxabs(moe_a(h)[0], moe_b(h)[0]), 1e-5)

    def test_train_dropless_modern(self):
        self._check_train(_tiny.tiny_moe(cap=0.0))

    def test_train_dropless_gelu(self):
        self._check_train(_tiny.tiny_moe(cap=0.0, modern=False))

    def test_train_dropless_uneven(self):
        """Перекошенный роутер: часть экспертов пустые, размеры групп разные."""
        cfg = _tiny.tiny_moe(cap=0.0)
        x, y = _tiny.batch(5)
        a, b = self._pair(cfg)
        for m in (a, b):
            with torch.no_grad():
                for blk in m.blocks:
                    blk.mlp.router.weight[:3] *= 30
                    blk.mlp.ebias[5:] = -1e4  # эксперты 5..7 не выбираются никогда → пустые группы
        la, ia, ga = run(a, x, y)
        lb, ib, gb = run(b, x, y)
        self.assertTrue((ia["counts"] == 0).any(), "пустых экспертов нет — тест не про то")
        self.assertLessEqual(maxabs(la, lb), 1e-5)
        self.assertLessEqual(max(relerr(gb[n], ga[n]) for n in ga), 1e-5)

    def test_cap_training_unaffected(self):
        """С cap > 0 в обучении grouped не используется: побитово как bmm."""
        x, y = _tiny.batch(6)
        a, b = self._pair(_tiny.tiny_moe(cap=1.5))
        la, _, ga = run(a, x, y)
        lb, _, gb = run(b, x, y)
        self.assertTrue(torch.equal(la, lb))
        for n in ga:
            self.assertTrue(torch.equal(ga[n], gb[n]), n)

    def test_eval_and_cache(self):
        """Оценка (cap 1.5 → без потерь) и генерация с KV-кэшем: grouped ≈ bmm."""
        x, _ = _tiny.batch(7)
        a, b = self._pair(_tiny.tiny_moe(cap=1.5))
        a.eval()
        b.eval()
        with torch.no_grad():
            self.assertLessEqual(maxabs(a(x, all_logits=True), b(x, all_logits=True)), 1e-5)
            ca, cb = a.new_cache(), b.new_cache()
            sa, sb = a.step(x[:1, :10], ca), b.step(x[:1, :10], cb)
            self.assertLessEqual(maxabs(sa, sb), 1e-5)
            for t in range(10, 14):
                sa, sb = a.step(x[:1, t:t + 1], ca), b.step(x[:1, t:t + 1], cb)
                self.assertLessEqual(maxabs(sa, sb), 1e-5)


class TestActCkpt(Base):
    """п. 3: act_ckpt = n_layer против 0, fp32."""

    def _check(self, cfg, prep=None, seed=8):
        x, y = _tiny.batch(seed)
        a, b = _tiny.build(cfg), _tiny.build(cfg)
        for m in (a, b):
            if prep:
                prep(m)
        b.set_runtime(act_ckpt=cfg["n_layer"])
        calls = []
        real = model_arch.checkpoint

        def counting(*args, **kw):
            calls.append(1)
            return real(*args, **kw)

        model_arch.checkpoint = counting
        try:
            la, ia, ga = run(a, x, y)
            lb, ib, gb = run(b, x, y)
        finally:
            model_arch.checkpoint = real
        self.assertEqual(len(calls), cfg["n_layer"], "checkpoint не вызван на каждом блоке")
        self.assertLessEqual(maxabs(la, lb), 1e-6)
        for key in ("counts", "q", "drop"):
            if key in ia:
                self.assertLessEqual(maxabs(ia[key].float(), ib[key].float()), 1e-6, key)
        self.assertEqual(sorted(ga), sorted(gb))
        for n in ga:
            self.assertLessEqual(maxabs(ga[n], gb[n]), 1e-6, n)
        return ia

    def test_dense(self):
        self._check(_tiny.tiny_dense())

    def test_moe_dropless(self):
        self._check(_tiny.tiny_moe(cap=0.0))

    def test_moe_cap_bias_quantile(self):
        info = self._check(_tiny.tiny_moe(cap=1.5))
        self.assertIn("q", info)

    def test_moe_grouped_ckpt(self):
        self._check(_tiny.tiny_moe(cap=0.0), prep=lambda m: m.set_runtime(moe_impl="grouped"))

    def test_planted_ties(self):
        """Нулевой роутер: все логиты равны → равные ключи сортировки, массовые отбрасывания за C.
        Эталон — тот же устойчивый порядок без checkpoint; пересчёт обязан повторить раскладку."""
        def prep(m):
            with torch.no_grad():
                for blk in m.blocks:
                    blk.mlp.router.weight.zero_()
                    blk.mlp.stable = True

        info = self._check(_tiny.tiny_moe(cap=1.5), prep=prep)
        self.assertGreater(info["drop"].item(), 0.1, "нет отбрасываний — равенства не проверены")

    def test_eval_and_nograd_unchanged(self):
        """В eval и без градиента checkpoint не используется: логиты побитово как без него."""
        cfg = _tiny.tiny_moe(cap=1.5)
        x, _ = _tiny.batch(9)
        a, b = _tiny.build(cfg), _tiny.build(cfg)
        b.set_runtime(act_ckpt=2)
        for blk in a.blocks:
            blk.mlp.stable = True  # тот же порядок сортировки, разница только в checkpoint
        with torch.no_grad():
            a.eval()
            b.eval()
            self.assertTrue(torch.equal(a(x, all_logits=True), b(x, all_logits=True)))
            a.train()
            b.train()
            self.assertTrue(torch.equal(a(x, all_logits=True), b(x, all_logits=True)))


if __name__ == "__main__":
    unittest.main()
