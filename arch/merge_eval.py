"""
Смешивание весов базовой модели и модели после SFT (WiSE-FT): θ = (1-α)·θ_sft + α·θ_base.
Для каждого α — чат-ответы на 500 фактов (жадно, коротким лимитом: факт должен прозвучать в начале ответа),
доля остановок на <|endoftext|> и средняя длина ответа. Опционально --suffix дописывается к вопросу.

Запуск из nanoGPT/:
  .venv/bin/python arch/merge_eval.py --base=arch/runs/moe110/model.pt --sft=arch/runs/moe110_sft/model.pt \
      --alphas=0,0.2,0.4 --out=arch/runs/sft_damage/moe_merge.json
  --save_alpha=0.3 --save=path.pt  → сохранить смесь в формате model.pt
"""
import argparse
import json
import os
import sys

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
NANO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, NANO)
from arch_adapter import ArchAsGPT  # noqa: E402
from chat_format import EOS_TOKEN, USER_TOKEN, build_inference_prompt_ids  # noqa: E402
from eval_facts import greedy_many  # noqa: E402
from facts_ru import is_correct, load_facts  # noqa: E402
from model_arch import ArchConfig, GPTArch  # noqa: E402


def sd(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["cfg"], {k.removeprefix("_orig_mod."): v.float() for k, v in ck["model"].items()}


def mix(base, sft, a):
    return {k: (1 - a) * sft[k] + a * base[k] if k in base else sft[k] for k in sft}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--alphas", default="0,0.2,0.4")
    ap.add_argument("--out", default="")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64, help="строк генерации за раз; 0 — по одной, как раньше")
    ap.add_argument("--facts", default=os.path.join(HERE, "facts_ru_500.jsonl"))
    ap.add_argument("--tokenizer", default=os.path.join(NANO, "tokenizer_ru", "tokenizer.json"))
    ap.add_argument("--save_alpha", type=float, default=None)
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    cfg, sft = sd(a.sft)
    _, base = sd(a.base)
    if a.save:
        torch.save({"model": mix(base, sft, a.save_alpha), "cfg": cfg,
                    "info": {"merge": {"base": a.base, "sft": a.sft, "alpha": a.save_alpha}}}, a.save)
        print("saved", a.save)
        return
    facts = load_facts(a.facts)[: a.limit or None]
    tok = Tokenizer.from_file(a.tokenizer)
    stop = {tok.token_to_id(EOS_TOKEN), tok.token_to_id(USER_TOKEN)}
    net = GPTArch(ArchConfig(block_size=1024, **cfg))
    res = {"base": a.base, "sft": a.sft, "suffix": a.suffix, "max_new_tokens": a.max_new_tokens, "runs": {}}
    for al in [float(x) for x in a.alphas.split(",")]:
        net.load_state_dict(mix(base, sft, al))
        m = ArchAsGPT(net).eval().cuda()
        rows = []
        ids = [build_inference_prompt_ids(tok, [{"role": "user", "content": f["q"] + a.suffix}]) for f in facts]
        for f, (out, stopped) in zip(facts, greedy_many(m, ids, stop, a.max_new_tokens, "cuda", a.batch)):
            text = tok.decode(out).strip()
            rows.append({"cat": f["cat"], "q": f["q"], "ans": f["ans"], "out": text, "eos": stopped,
                         "tokens": len(out), "ok": is_correct(text, f["ans"])})
        ok = sum(r["ok"] for r in rows)
        cap = sum(r["ok"] for r in rows if r["cat"] == "столицы")
        summ = {"ok": ok, "capitals": cap, "n": len(rows), "eos": round(sum(r["eos"] for r in rows) / len(rows), 3),
                "avg_tokens": round(sum(r["tokens"] for r in rows) / len(rows), 1)}
        print(json.dumps({"alpha": al, **summ}, ensure_ascii=False), flush=True)
        res["runs"][str(al)] = {**summ, "rows": rows}
        net.cpu()
        net._graph_dec = net._batch_dec = None  # графы CUDA ссылаются на адреса весов, которые .cpu()/.cuda() меняют
        if a.out:
            json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
