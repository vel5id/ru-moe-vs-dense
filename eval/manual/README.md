# Meaning-based grading of the 500-fact evaluation

`<key>.jsonl` — what the model answered: `id, cat, q, ref` (keyword hints), `out` (first 400 chars of the answer).
`<key>.graded.jsonl` — blind verdict per answer: `id, ok, why` (Claude Haiku, no access to the keyword scores).
`corrections.json` — verdicts changed after reviewing by hand every case where the judge and the keyword check disagreed,
plus every group of identical answers graded differently across files. `summary.json` — counts (keyword vs meaning,
corrections applied) and exact McNemar tests `[a_only, b_only, p]`.

| Key | Model and stage |
|---|---|
| `pre_dense`, `pre_moe24`, `pre_moe64` | pretrained models, cloze |
| `sft1_*`, `sft2_*` | SFT v1 / v2 (Dense, MoE-24) |
| `v3_dense`, `v3_moe24`, `v3_moe64` | SFT v3 |
| `dpoC_dense` | Dense DPO lr 1e-6, α=1.0 — released `chat/` |
| `dpo_dense` | Dense DPO lr 3e-6, α=0.2 |
| `dpoAre_moe24` | MoE-24 DPO lr 1e-6 — released `chat/` (retrained run of `dpoA_moe24`, whose weights were not kept) |
| `dpoA_moe24`, `dpo_moe24` | MoE-24 DPO lr 1e-6 (first run) / lr 3e-6 |
| `dpo_moe64` | MoE-64 DPO lr 1e-6, α=1.0 — released `chat/` |
| `dpo0_moe64` | MoE-64 DPO lr 3e-6, α=0.2 |
| `ep2_pre`, `ep2_sft`, `ep2_dpo` | MoE-64 after a second pretraining epoch, then SFT v3 and DPO |
