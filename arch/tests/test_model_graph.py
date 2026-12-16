"""A1: разрывы графа dynamo (CPU, крошечная MoE, обучение, parts=True — как в цикле обучения).
Флаги выкл., act_ckpt и grouped не добавляют разрывов. Для grouped на CPU gmm подменяется на
_GMM — путь CUDA (у _gmm_ref цикл с .tolist() — синхронизация, на GPU его нет)."""
import unittest

import _tiny
import torch

import model_arch


def breaks(cfg, **rt):
    torch._dynamo.reset()
    m = _tiny.build(cfg)
    m.set_runtime(**rt)
    m.train()
    x, y = _tiny.batch(1)
    ex = torch._dynamo.explain(m)(x, y, parts=True)
    return ex.graph_count, ex.graph_break_count, [str(b.reason)[:200] for b in ex.break_reasons]


class TestGraphBreaks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(_tiny.CPU_THREADS)
        cls.prev = torch._dynamo.config.capture_scalar_outputs
        torch._dynamo.config.capture_scalar_outputs = True  # как bench_speed / train_ru110 с MoE

    @classmethod
    def tearDownClass(cls):
        torch._dynamo.config.capture_scalar_outputs = cls.prev
        torch._dynamo.reset()

    def _zero(self, cfg, **rt):
        g, b, why = breaks(cfg, **rt)
        self.assertEqual((g, b), (1, 0), f"{rt}: графов {g}, разрывов {b}: {why}")

    def test_cap_flags_off(self):
        self._zero(_tiny.tiny_moe(cap=1.5))

    def test_cap_act_ckpt(self):
        self._zero(_tiny.tiny_moe(cap=1.5), act_ckpt=2)

    def test_dense_act_ckpt(self):
        self._zero(_tiny.tiny_dense(), act_ckpt=2)

    def test_dropless_bmm(self):
        self._zero(_tiny.tiny_moe(cap=0.0))

    def test_dropless_grouped(self):
        if not hasattr(torch, "_grouped_mm"):
            self.skipTest("нет torch._grouped_mm")
        real = model_arch.gmm
        # путь CUDA: _GMM (bf16 внутри; мета-функция _grouped_mm принимает только bf16)
        model_arch.gmm = lambda a, b, offs: model_arch._GMM.apply(a, b, offs).to(a.dtype)
        try:
            self._zero(_tiny.tiny_moe(cap=0.0), moe_impl="grouped", act_ckpt=1)
        finally:
            model_arch.gmm = real


if __name__ == "__main__":
    unittest.main()
