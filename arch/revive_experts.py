"""Подготовка продолжения обучения MoE из ckpt.pt: новый ckpt.pt (шаг 0, своё расписание LR) с оживлёнными экспертами
или без них (контроль).

Мёртвый эксперт — доля назначений меньше --thresh от равной (по замеру на val, json от runs/expert_load/expert_load.py).
Оживление — копия живого «донора» (самые нагруженные по сумме весов гейта, по одному мёртвому на донора):
веса эксперта (строки fc, столбцы proj), строка роутера и поправка ebias копируются, к fc и роутеру добавляется
малый шум (--noise от нормы), чтобы копия разошлась с донором. Копия выбирается теми же токенами, и softmax гейта
делит вес донора на двоих, поэтому функция модели меняется мало (проверяется val до/после в run-скрипте).
Состояние оптимизатора у оживлённых срезов: импульс Muon и первый момент AdamW — 0, второй момент AdamW — как у донора.
"""
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_arch import ArchConfig, GPTArch  # noqa: E402


def opt_index(cfg):
    """→ (muon: имя→индекс в state Muon, adam: имя→индекс в state AdamW) в порядке make_opt (train_arch.py)."""
    with torch.device("meta"):
        m = GPTArch(ArchConfig(**{"block_size": 1024, **cfg}))
    name = {id(p): n for n, p in m.named_parameters()}
    hidden, other = m.param_groups()
    adam = [p for p in other if p.ndim >= 2] + [p for p in other if p.ndim < 2]
    return {name[id(p)]: i for i, p in enumerate(hidden)}, {name[id(p)]: i for i, p in enumerate(adam)}


def pick(counts, gmass, thresh):
    """→ [(слой, мёртвый, донор)]: доноры — живые по убыванию суммы весов гейта, по одному мёртвому на донора."""
    plan = []
    for li, (c, g) in enumerate(zip(counts, gmass)):
        c, g = torch.tensor(c, dtype=torch.float64), torch.tensor(g, dtype=torch.float64)
        share = c / c.sum() * len(c)
        dead = [int(e) for e in torch.nonzero(share < thresh).flatten()]
        donors = [int(e) for e in torch.argsort(g, descending=True) if share[e] >= thresh]
        if len(dead) > len(donors):
            raise ValueError(f"слой {li}: мёртвых {len(dead)} больше живых {len(donors)}")
        plan += [(li, d, donors[j]) for j, d in enumerate(dead)]
    return plan


@torch.no_grad()
def revive(ck, plan, noise, seed=0):
    """Правит ck (model + opts) на месте."""
    cfg = ck["cfg"]
    h, gen = cfg["expert_hidden"], torch.Generator().manual_seed(seed)
    sd = ck["model"]
    mu, ad = opt_index(cfg)
    st_mu, st_ad = ck["opts"][0]["state"], ck["opts"][1]["state"]

    def jitter(t):
        return t + torch.randn(t.shape, generator=gen).to(t) * noise * t.float().norm() / t.numel() ** 0.5

    for li, d, s in plan:
        p = f"blocks.{li}.mlp."
        rd, rs = slice(d * h, (d + 1) * h), slice(s * h, (s + 1) * h)
        sd[p + "fc.weight"][rd] = jitter(sd[p + "fc.weight"][rs])
        sd[p + "proj.weight"][:, rd] = sd[p + "proj.weight"][:, rs]
        sd[p + "router.weight"][d] = jitter(sd[p + "router.weight"][s])
        sd[p + "ebias"][d] = sd[p + "ebias"][s]
        st_mu[mu[p + "fc.weight"]]["momentum_buffer"][rd] = 0
        st_mu[mu[p + "proj.weight"]]["momentum_buffer"][:, rd] = 0
        ra = st_ad[ad[p + "router.weight"]]
        ra["exp_avg"][d] = 0
        ra["exp_avg_sq"][d] = ra["exp_avg_sq"][s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="ckpt.pt исходного обучения")
    ap.add_argument("--out", required=True, help="каталог нового прогона (туда пишется ckpt.pt)")
    ap.add_argument("--load", help="json загрузки экспертов (expert_load.py); без него — контроль без оживления")
    ap.add_argument("--thresh", type=float, default=0.1)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--lr", type=float, required=True, help="пиковый LR продолжения (base_lrs масштабируются)")
    a = ap.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    plan = []
    if a.load:
        ld = json.load(open(a.load))
        plan = pick(ld["counts"], ld["gmass"], a.thresh)
        revive(ck, plan, a.noise)
    ck["base_lrs"] = [[a.lr for _ in g] for g in ck["base_lrs"]]
    src_step = ck["step"]
    ck["step"], ck["t_used"] = 0, 0.0
    ck.pop("tokens_seen", None)
    os.makedirs(a.out, exist_ok=True)
    torch.save(ck, os.path.join(a.out, "ckpt.pt"))
    rep = {"src": a.src, "src_step": src_step, "lr": a.lr, "thresh": a.thresh, "noise": a.noise, "revived": len(plan),
           "per_layer": {li: sum(1 for x in plan if x[0] == li) for li in sorted({x[0] for x in plan})},
           "plan": plan}
    json.dump(rep, open(os.path.join(a.out, "revive.json"), "w"))
    print(json.dumps({k: v for k, v in rep.items() if k != "plan"}))


if __name__ == "__main__":
    main()
