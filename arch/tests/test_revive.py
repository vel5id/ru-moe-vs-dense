"""Оживление экспертов (revive_experts.py) и центрирование поправки ebias (bias_center)."""
import unittest

import _tiny
import torch

import revive_experts as rv
from train_arch import make_opt

torch.set_num_threads(_tiny.CPU_THREADS)


def tiny_ck(**kw):
    cfg = _tiny.tiny_moe(bias_quantile=0.0, gate_floor=0.0, bias_balance=0.01, **kw)
    m = _tiny.build(cfg)
    opts = make_opt(m, "muon", 1e-3, 0.1)
    x, y = _tiny.batch()
    m(x, y).backward()
    for o in opts:
        o.step()
    return m, opts, {"model": {k: v.clone() for k, v in m.state_dict().items()},
                     "opts": [o.state_dict() for o in opts], "cfg": cfg, "base_lrs": [[1e-3], [1e-3, 1e-3]], "step": 7}


class TestRevive(unittest.TestCase):
    def test_opt_index_matches_make_opt(self):
        m, opts, ck = tiny_ck()
        mu, ad = rv.opt_index(ck["cfg"])
        sd = dict(m.named_parameters())
        for n, i in mu.items():
            self.assertEqual(ck["opts"][0]["state"][i]["momentum_buffer"].shape, sd[n].shape, n)
        for n, i in ad.items():
            self.assertEqual(ck["opts"][1]["state"][i]["exp_avg"].shape, sd[n].shape, n)
        self.assertIn("blocks.0.mlp.router.weight", ad)
        self.assertIn("blocks.0.mlp.fc.weight", mu)

    def test_pick_one_dead_per_donor(self):
        counts = [[100, 0, 50, 1, 49]]
        gmass = [[10, 0, 30, 0.1, 5]]
        plan = rv.pick(counts, gmass, 0.1)
        self.assertEqual(plan, [(0, 1, 2), (0, 3, 0)])  # доноры по убыванию gmass: 2, 0, 4

    def test_revive_copies_donor_and_resets_state(self):
        _, _, ck = tiny_ck()
        before = {k: v.clone() for k, v in ck["model"].items()}
        h = ck["cfg"]["expert_hidden"]
        rv.revive(ck, [(1, 3, 5)], noise=0.0)
        sd, p = ck["model"], "blocks.1.mlp."
        self.assertTrue(torch.equal(sd[p + "fc.weight"][3 * h:4 * h], before[p + "fc.weight"][5 * h:6 * h]))
        self.assertTrue(torch.equal(sd[p + "proj.weight"][:, 3 * h:4 * h], before[p + "proj.weight"][:, 5 * h:6 * h]))
        self.assertTrue(torch.equal(sd[p + "router.weight"][3], before[p + "router.weight"][5]))
        self.assertEqual(sd[p + "ebias"][3].item(), before[p + "ebias"][5].item())
        others = [e for e in range(8) if e != 3]  # остальные эксперты и слой 0 не тронуты
        self.assertTrue(torch.equal(sd[p + "router.weight"][others], before[p + "router.weight"][others]))
        self.assertTrue(torch.equal(sd["blocks.0.mlp.fc.weight"], before["blocks.0.mlp.fc.weight"]))
        mu, ad = rv.opt_index(ck["cfg"])
        mb = ck["opts"][0]["state"][mu[p + "fc.weight"]]["momentum_buffer"]
        self.assertEqual(mb[3 * h:4 * h].abs().sum().item(), 0.0)
        self.assertGreater(mb[5 * h:6 * h].abs().sum().item(), 0.0)
        ra = ck["opts"][1]["state"][ad[p + "router.weight"]]
        self.assertEqual(ra["exp_avg"][3].abs().sum().item(), 0.0)
        self.assertTrue(torch.equal(ra["exp_avg_sq"][3], ra["exp_avg_sq"][5]))

    def test_revived_ckpt_loads_and_clone_is_selected(self):
        _, _, ck = tiny_ck()
        rv.revive(ck, [(0, 2, 6)], noise=0.0)
        m = _tiny.build(ck["cfg"])
        m.load_state_dict(ck["model"])
        for o, s in zip(make_opt(m, "muon", 1e-3, 0.1), ck["opts"]):
            o.load_state_dict(s)
        mlp = m.blocks[0].mlp
        x = torch.randn(50, 64)
        adj = mlp.router(x) + mlp.ebias
        self.assertTrue(torch.equal(adj[:, 2], adj[:, 6]))  # копия получает ровно логиты донора


class TestBiasCenter(unittest.TestCase):
    def test_center_keeps_selection_and_zero_mean(self):
        cnt = torch.tensor([[5., 1, 9, 0, 3, 3, 2, 7]] * 2)
        a = _tiny.build(_tiny.tiny_moe(bias_quantile=0.0, gate_floor=0.0, bias_balance=0.01))
        b = _tiny.build(_tiny.tiny_moe(bias_quantile=0.0, gate_floor=0.0, bias_balance=0.01, bias_center=True))
        for _ in range(30):
            a.update_expert_bias(cnt)
            b.update_expert_bias(cnt)
        ea, eb = a.blocks[0].mlp.ebias, b.blocks[0].mlp.ebias
        self.assertGreater(abs(ea.mean().item()), 1e-3)  # без центрирования среднее дрейфует
        self.assertLess(abs(eb.mean().item()), 1e-6)
        logits = torch.randn(40, 8)
        self.assertTrue(torch.equal((logits + ea).topk(2, -1).indices, (logits + eb).topk(2, -1).indices))


if __name__ == "__main__":
    unittest.main()
