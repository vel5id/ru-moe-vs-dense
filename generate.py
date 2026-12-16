"""Chat with a released model: python generate.py <model_dir> "вопрос" [--max_new 200] [--sample].

<model_dir> is a `base/` or `chat/` folder from the Hugging Face repo (config.json + model.safetensors);
tokenizer.json is taken from the parent folder or from tokenizer_ru/. Base models get the text as a plain prompt.
"""
import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "arch"))
sys.path.insert(0, HERE)
from arch_adapter import ArchAsGPT, CachedLM  # noqa: E402
from chat_format import EOS_TOKEN, USER_TOKEN, build_inference_prompt_ids  # noqa: E402
from model_arch import ArchConfig, GPTArch  # noqa: E402


def load(model_dir, device):
    meta = json.load(open(os.path.join(model_dir, "config.json")))
    g = GPTArch(ArchConfig(**meta["arch"]))
    missing, unexpected = g.load_state_dict(load_file(os.path.join(model_dir, "model.safetensors")), strict=False)
    assert set(missing) <= {"head.weight"} and not unexpected, (missing, unexpected)  # head is tied to wte
    return ArchAsGPT(g.float()).eval().to(device)


def find_tokenizer(model_dir):
    for p in (os.path.join(model_dir, "..", "tokenizer.json"), os.path.join(HERE, "tokenizer_ru", "tokenizer.json")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("tokenizer.json")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("prompt")
    ap.add_argument("--max_new", type=int, default=200)
    ap.add_argument("--sample", action="store_true", help="top-k 50, temperature 0.7 instead of greedy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    tok = Tokenizer.from_file(find_tokenizer(a.model_dir))
    m = load(a.model_dir, a.device)
    chat = os.path.basename(os.path.normpath(a.model_dir)) != "base"
    ids = (build_inference_prompt_ids(tok, [{"role": "user", "content": a.prompt}]) if chat
           else tok.encode(a.prompt).ids)  # как в оценке cloze
    stop = {tok.token_to_id(EOS_TOKEN), tok.token_to_id(USER_TOKEN)}
    lm, out = CachedLM(m, ids, a.max_new, a.device, use_cache="graph" if a.device.startswith("cuda") else True), []
    for _ in range(a.max_new):
        lg = lm.next()
        if a.sample:
            v, i = torch.topk(lg / 0.7, 50)
            t = int(i[torch.multinomial(torch.softmax(v, -1), 1)])
        else:
            t = int(lg.argmax())
        if t in stop:
            break
        out.append(t)
        lm.push(t)
    print(tok.decode(out) if chat else a.prompt + tok.decode(out))


if __name__ == "__main__":
    main()
