"""batcher.Prefetcher: те же батчи, что у прежней встроенной выборки, и то же продолжение после чекпойнта."""
import unittest

import _tiny  # noqa: F401  (путь к коду)
import numpy as np
import torch
from batcher import Prefetcher, inline_batch


def data(n=50_000, seed=3):
    return np.random.default_rng(seed).integers(0, 65535, size=n, dtype=np.uint16)


class TestPrefetcher(unittest.TestCase):
    B, T = 4, 16

    def inline(self, train, seed, n, state=None):
        rng = np.random.default_rng(seed)
        if state is not None:
            rng.bit_generator.state = state
        return [inline_batch(train, rng, self.B, self.T, "cpu") for _ in range(n)]

    def test_equal_200(self):
        train = data()
        for seed in (0, 1):
            ref = self.inline(train, seed, 200)
            pf = Prefetcher(train, np.random.default_rng(seed), self.B, self.T, depth=2, device="cpu")
            got = [pf.next() for _ in range(200)]
            pf.close()
            for i, (x, y) in enumerate(zip(got, ref)):
                self.assertEqual(x.dtype, torch.int64)
                self.assertTrue(torch.equal(x, y), f"seed {seed}, микробатч {i}")

    def test_inline_is_old_line(self):  # эталон — дословно прежняя строка цикла
        train = data()
        r1, r2 = np.random.default_rng(0), np.random.default_rng(0)
        for _ in range(5):
            st = r1.integers(0, len(train) - self.T - 1, size=self.B)
            old = torch.from_numpy(train[st[:, None] + np.arange(self.T + 1)].astype(np.int64))
            self.assertTrue(torch.equal(old, inline_batch(train, r2, self.B, self.T, "cpu")))

    def test_resume_37(self):
        train = data()
        for seed in (0, 1):
            ref = self.inline(train, seed, 87)
            for depth in (1, 2, 3):
                pf = Prefetcher(train, np.random.default_rng(seed), self.B, self.T, depth=depth, device="cpu")
                for _ in range(37):
                    pf.next()
                state = pf.rng_state()  # это пишется в чекпойнт
                pf.close()
                rng = np.random.default_rng(12345)  # продолжение: новое rng с сохранённым состоянием
                rng.bit_generator.state = state
                pf2 = Prefetcher(train, rng, self.B, self.T, depth=depth, device="cpu")
                got = [pf2.next() for _ in range(50)]
                pf2.close()
                for i, x in enumerate(got):
                    self.assertTrue(torch.equal(x, ref[37 + i]), f"seed {seed} depth {depth} батч {37 + i}")


if __name__ == "__main__":
    unittest.main()
