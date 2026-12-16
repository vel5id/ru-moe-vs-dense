"""BatchDecoder / generate_batch (CPU, fp32, крошечные модели, без CUDA graph — тот же шаг исполняется сразу).
Эталон — пошаговая генерация с KV-кэшем по одной строке (GPTArch.step + KVCache, fp32; CachedLM на CPU
включает autocast bf16, поэтому не годится для сравнения логитов). Промпты разной длины:
проверяются дополнение справа, позиции RoPE/wpe по строкам, маска и остановка по стоп-токену."""
import unittest

import _tiny
import torch

from arch_adapter import generate_batch
from model_arch import BatchDecoder


class Ref:
    """Одна строка: KV-кэш без графа и без autocast. next() → логиты (V,), push(tok)."""

    def __init__(self, g, ids):
        self.g, self.cache, self.new = g, g.new_cache(), list(ids)

    def next(self):
        return self.g.step(torch.tensor(self.new)[None], self.cache)[0]

    def push(self, tok):
        self.new = [tok]


def ref_greedy(g, ids, stop, n):
    out, lm = [], Ref(g, ids)
    for _ in range(n):
        nx = int(lm.next().argmax())
        if nx in stop:
            return out, True
        out.append(nx)
        lm.push(nx)
    return out, False


class TestBatchDecode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(_tiny.CPU_THREADS)

    def models(self):
        torch.manual_seed(0)
        return {"moe": _tiny.build(_tiny.tiny_moe(cap=0.0, block_size=64)).eval(),
                "dense": _tiny.build(_tiny.tiny_dense(block_size=64)).eval(),
                "legacy": _tiny.build(_tiny.tiny_dense(block_size=64, modern=False)).eval()}

    def prompts(self):
        g = torch.Generator().manual_seed(1)
        return [torch.randint(0, _tiny.VOCAB, (n,), generator=g).tolist() for n in (3, 11, 1, 7, 20)]

    def test_logits_match_single(self):
        """Логиты префилла и шагов с подстановкой одних и тех же токенов совпадают с построчным KV-кэшем."""
        for name, g in self.models().items():
            ps = self.prompts()
            dec = BatchDecoder(g, len(ps))
            lg = dec.prefill(ps)
            feed = torch.tensor([5, 9, 2, 7, 1])
            refs = [Ref(g, p) for p in ps]
            for step in range(4):
                ref = torch.stack([r.next() for r in refs])
                torch.testing.assert_close(lg, ref, atol=1e-4, rtol=1e-4, msg=f"{name} шаг {step}")
                for r, t in zip(refs, feed.tolist()):
                    r.push(t)
                lg = dec.decode(feed)
                feed = (feed * 3 + 1) % _tiny.VOCAB

    def test_greedy_matches_single(self):
        """Жадная генерация батчами (в т.ч. неполный последний батч) = построчной, включая стоп-токены."""
        for name, g in self.models().items():
            ps = self.prompts()
            stop = {int(ref_greedy(g, ps[0], set(), 3)[0][2])}  # токен, который точно встретится — проверка остановки
            want = [ref_greedy(g, p, stop, 12) for p in ps]
            for batch in (5, 2):
                got = generate_batch(g, ps, stop, 12, greedy=True, batch=batch)
                self.assertEqual(got, want, f"{name} batch={batch}")
            self.assertTrue(any(st for _, st in want), "стоп-токен должен сработать хотя бы раз")

    def test_context_edge(self):
        """Промпт почти во весь контекст: строка обрывается на краю, без выхода за буфер."""
        g = self.models()["moe"]
        long = list(range(1, 60))  # block_size 64
        (out, st), = generate_batch(g, [long], set(), 20, batch=1)
        self.assertFalse(st)
        self.assertEqual(len(out), 64 - 1 - len(long))

    def test_sampling_shapes(self):
        """Сэмплинг со штрафом за повторы: длины в пределах лимита, токены из словаря."""
        g = self.models()["moe"]
        torch.manual_seed(3)
        res = generate_batch(g, self.prompts(), set(), 8, greedy=False, batch=3)
        self.assertEqual(len(res), 5)
        for out, st in res:
            self.assertEqual(len(out), 8)
            self.assertFalse(st)
            self.assertTrue(all(0 <= t < _tiny.VOCAB for t in out))


if __name__ == "__main__":
    unittest.main()
