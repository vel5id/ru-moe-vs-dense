# Dense vs MoE at equal compute per token — small Russian LMs from scratch

Three Russian language models trained from scratch on the same ~3B tokens with the same tokenizer, depth, width,
optimizer and schedule. The only difference is the MLP block:

| Model | Total params | Active per token | MLP |
|---|---|---|---|
| Dense 110M | 110,100,480 | 110,100,480 | one MLP, hidden 3072 (ReLU²) |
| MoE-24 | 223,568,929 | 110,322,721 | 24 experts × hidden 384, top-8 (8 × 384 = 3072) |
| MoE-64 | 507,053,569 | 110,691,841 | 64 experts × hidden 384, top-8 |

Common: 12 layers, d=768, 12 heads, RoPE, QK-norm, ReLU², tied embeddings, context 1024, own 32k BPE tokenizer,
AdamW, peak lr 3e-3, 15,258 steps × 196,608 tokens ≈ 3.0B tokens. Each model then went through the same
SFT v3 → DPO recipe.

Weights: Hugging Face `Velsid/ru-dense-110m`, `Velsid/ru-moe-224m-a110m`, `Velsid/ru-moe-507m-a110m`,
`Velsid/ru-moe-507m-a110m-2ep` (MoE-64 + a second pretraining epoch). Each has `base/` and `chat/`.

## Results

![Dense vs MoE: correct answers out of 500 factual questions at each stage (pretrain, SFT v3, DPO), and pretraining cost](assets/dense_vs_moe.png)

500 Russian factual questions (`arch/facts_ru_500.jsonl`), every answer graded for meaning: blind grading by an LLM
judge (Claude Haiku), then every disagreement with the keyword check reviewed by hand (`eval/manual/`). The keyword
check alone is in parentheses: it also counts confident wrong statements that contain the right word ("Paris is the
capital of French Polynesia"). Cloze = the pretrained model completes a sentence; t48 = chat answer, greedy, up to
48 tokens. DPO = the better of two variants per model (lr 1e-6 or 3e-6); this is the released `chat/`.

| | Dense 110M | MoE-24 | MoE-64 |
|---|---|---|---|
| Val loss, shared held-out set | 2.8201 | 2.7898 | 2.7765 |
| Pretrain, cloze | **83** (89) | **112** (118) | **111** (118) |
| SFT v3, t48 | **96** (104) | **123** (127) | **109** (114) |
| DPO, t48 | **106** (111) | **122** (130) | **115** (121) |

- MoE-24 vs Dense after pretraining: 112 vs 83 facts (exact McNemar p = 0.0006).
- After SFT v3 → DPO the gap shrinks: Dense 106 vs MoE-24 122 (p = 0.09) and MoE-64 115 (p = 0.35) — no longer significant.
- MoE-64 vs MoE-24: 2.3× the parameters, −0.013 val loss, no extra facts (111 vs 112, p = 1.0).
- Data: Dense was pretrained on `ru110` (Wikipedia + FineWeb-2 rus_Cyrl), the MoE models on `ru110_clean`
  (the same corpus with 178,710 FineWeb-2 documents from excluded topic clusters dropped). Val loss above is on the
  unfiltered held-out set used by all three.
- Single seed per model; the DPO variant was picked on the same 500 questions; generation noise ≈ ±5 answers between runs.

## Quick start

```bash
pip install -r requirements.txt
huggingface-cli download Velsid/ru-moe-224m-a110m --local-dir models/ru-moe-224m-a110m
python generate.py models/ru-moe-224m-a110m/chat "Какая столица Китая?"
# → Столицей Китая является Пекин.   (CUDA; on CPU: Столица Китая — Пекин.)
python generate.py models/ru-moe-224m-a110m/base "Столица Франции —" --max_new 12
```

Works on CPU and CUDA. Weights are stored as they sit in memory during generation (embedding fp32, linear layers
bf16), so greedy outputs on CUDA match the reported evaluations; on CPU the wording can differ slightly.

## Layout

| Path | What |
|---|---|
| `arch/model_arch.py` | the model: dense and MoE blocks, KV cache, batched decoding with CUDA graphs |
| `arch/moe_triton.py` | Triton grouped-GEMM kernels for MoE (training and inference) |
| `arch/train_ru110.py` | pretraining (dense and MoE: `--n_expert 24 --top_k 8 --expert_hidden 384`) |
| `arch/sft_ru110.py` | SFT (all weights or router frozen), with pretraining batches mixed in |
| `arch/dpo_ru.py` | DPO pair generation and training |
| `arch/eval_facts.py`, `arch/merge_eval.py`, `arch/facts_ru.py` | the 500-fact evaluation |
| `arch/prepare_ru110.py`, `arch/dedup_ru110.py`, `arch/*_fineweb.py` | pretraining data pipeline |
| `arch/prepare_sft_ru*.py`, `arch/gen_qa_deepseek.py` | SFT data (alpaca-cleaned-ru, T-Wix, DeepSeek-distilled Q&A) |
| `arch/revive_experts.py` | restarting training with dead-expert revival |
| `arch/tests/` | CPU unit tests |
| `eval/manual/` | per-answer meaning grades for the 500 facts, corrections and the resulting counts/p-values |
| `tokenizer_ru/tokenizer.json`, `arch/train_tokenizer_ru.py` | 32k BPE tokenizer |
| `generate.py` | load released weights and chat |

Code comments and logs are in Russian.

## Reproducing

```bash
python arch/train_ru110.py --data data/ru110 --out runs/dense                     # Dense
python arch/train_ru110.py --data data/ru110_clean --out runs/moe24 \
    --n_expert 24 --top_k 8 --expert_hidden 384 --conf_head                       # MoE-24
python arch/sft_ru110.py --init runs/moe24/model.pt --out runs/moe24_sft --data data/instruction_ru_v3 \
    --pretrain_data data/ru110_clean --pretrain_every 8 --train noroute
python arch/dpo_ru.py gen   --sft runs/moe24_sft/model.pt --out runs/moe24_dpo/pairs.jsonl
python arch/dpo_ru.py train --sft runs/moe24_sft/model.pt --pairs runs/moe24_dpo/pairs.jsonl --out runs/moe24_dpo/A --lr 1e-6
python arch/eval_facts.py --ckpt runs/moe24/model.pt --mode cloze --out runs/moe24/cloze.json
```

The exact config of each released model (including MoE balancing settings) is in its `config.json` (`arch`, `info`).

Hardware: pretraining on one RTX 4090 (RunPod), the rest on an RTX 5060 Ti 16 GB.

## Tests

```bash
cd arch/tests && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONPATH=..:. python -m unittest discover -s . -p "test_*.py"
```

## License

Code: MIT. Weights: Apache-2.0. Training data keep their own licenses: FineWeb-2 and T-Wix (ODC-By),
d0rj/alpaca-cleaned-ru (CC BY 4.0), Russian Wikipedia (CC BY-SA). Part of the SFT data was generated with the DeepSeek API.
The project started as a fork of [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) (MIT).
