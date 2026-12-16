"""Обратная совместимость и «флаги выключены = как было».

TestTinyFlagsOff (всегда, быстро): текущий model_arch на крошечных моделях побитово совпадает с orig_code
  (логиты, loss, все градиенты; dense, MoE без потерь, MoE с cap 1.5).
TestBackcompat (только RUN_BACKCOMPAT=1, через gates.sh backcompat): строгая загрузка runs/moe110/model.pt и
  runs/ru110/ckpt.pt, логиты на фиксированных 64 токенах сверяются с tests/ref_logits.pt (atol 1e-5).
"""
import os
import unittest

import _tiny
import torch


class TestTinyFlagsOff(unittest.TestCase):
    def _check(self, cfg):
        torch.set_num_threads(_tiny.CPU_THREADS)
        orig = _tiny.load_orig()
        x, y = _tiny.batch(1)
        new_m, old_m = _tiny.build(cfg), _tiny.build(cfg, mod=orig)
        with torch.no_grad():
            new_m.eval()
            old_m.eval()
            self.assertTrue(torch.equal(new_m(x, all_logits=True), old_m(x, all_logits=True)), "eval-логиты")
        ln, gn = _tiny.loss_and_grads(new_m, x, y)
        lo, go = _tiny.loss_and_grads(old_m, x, y)
        self.assertTrue(torch.equal(ln, lo), f"loss {ln.item()} vs {lo.item()}")
        self.assertEqual(sorted(gn), sorted(go))
        for n in gn:
            self.assertTrue(torch.equal(gn[n], go[n]), f"градиент {n}")

    def test_dense(self):
        self._check(_tiny.tiny_dense())

    def test_moe_dropless(self):
        self._check(_tiny.tiny_moe(cap=0.0))

    def test_moe_cap(self):
        self._check(_tiny.tiny_moe(cap=1.5))


@unittest.skipUnless(os.environ.get("RUN_BACKCOMPAT") == "1", "только через gates.sh backcompat (тяжёлые чекпоинты)")
class TestBackcompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = torch.load(_tiny.REF_LOGITS, map_location="cpu", weights_only=False)

    def _check(self, name):
        idx = self.ref["idx"]
        self.assertTrue(torch.equal(idx, _tiny.backcompat_input()), "вход сменился (val.bin?)")
        got = _tiny.backcompat_logits(_tiny.BACKCOMPAT[name], idx)
        ref = self.ref[name]
        self.assertEqual(got.shape, ref.shape)
        err = (got - ref).abs().max().item()
        print(f"backcompat {name}: max|Δ| = {err:.3e}", flush=True)
        self.assertLessEqual(err, 1e-5)

    def test_moe110(self):
        self._check("moe110")

    def test_ru110(self):
        self._check("ru110")


if __name__ == "__main__":
    unittest.main()
