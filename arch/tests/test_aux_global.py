"""--aux_global: штраф Switch с долями загрузки f по всему прошлому шагу (global-batch LBL, arXiv 2501.11873).

- выключен → aux = E·Σ f_i·P_i с f текущего микробатча (как раньше), буфера gfreq нет, state_dict прежний;
- включён → до первого шага f равномерна; update_expert_bias кладёт в gfreq доли из counts шага, aux считается с ними;
- градиент aux идёт только через P (f — константа) — у роутера он есть.
"""
import unittest

import _tiny
import torch


def moe_info(m, x, y):
    m.train()
    m.zero_grad(set_to_none=True)
    loss, info = m(x, y, parts=True)
    loss.backward()
    return info


class AuxGlobal(unittest.TestCase):
    def test_off_unchanged(self):
        a = _tiny.build(_tiny.tiny_moe(aux_coef=0.01, bias_quantile=0.0, gate_floor=0.0))
        self.assertFalse(any("gfreq" in k for k in a.state_dict()))
        self.assertIsNone(a.blocks[0].mlp.gfreq)

    def test_global_freq_used(self):
        cfg = _tiny.tiny_moe(aux_coef=0.01, bias_quantile=0.0, gate_floor=0.0, aux_global=True)
        m = _tiny.build(cfg)
        x, y = _tiny.batch(3)
        E = cfg["n_expert"]
        for blk in m.blocks:
            self.assertTrue(torch.allclose(blk.mlp.gfreq, torch.full((E,), 1.0 / E)))
        info = moe_info(m, x, y)
        # равномерная f → aux = E·Σ P_i/E = Σ P_i = 1 в каждом слое
        self.assertAlmostEqual(info["aux"].item(), 1.0, places=5)
        cnt = info["counts"].float()
        m.update_expert_bias(info["counts"])
        for blk, row in zip(m.blocks, cnt):
            self.assertTrue(torch.allclose(blk.mlp.gfreq, row / row.sum()))
        # тот же батч: aux с f прошлого шага совпадает с микробатчевым (раскладка та же)
        ref = _tiny.build(_tiny.tiny_moe(aux_coef=0.01, bias_quantile=0.0, gate_floor=0.0))
        ref.load_state_dict({k: v for k, v in m.state_dict().items() if "gfreq" not in k})
        a = moe_info(m, x, y)["aux"].item()
        b = moe_info(ref, x, y)["aux"].item()
        self.assertAlmostEqual(a, b, places=5)
        self.assertGreater(m.blocks[0].mlp.router.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
