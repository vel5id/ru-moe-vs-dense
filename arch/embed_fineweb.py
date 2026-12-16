"""
Эмбеддинги всего FineWeb-2 ru (тот же Embedder, что в cluster_fineweb.py: e5-small, max_len 512) —
по одному fp16-массиву на parquet-файл, строки в порядке файла. После этого разметка корпуса любым набором
центроидов (label_fineweb.py) занимает секунды. Возобновляемо: прогресс по row group в progress.json.

Запуск из nanoGPT/:  .venv/bin/python arch/embed_fineweb.py
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cluster_fineweb import FW, Embedder  # noqa: E402

DIM = 384


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "fineweb_emb"))
    ap.add_argument("--max_groups", type=int, default=0, help="для проверки: остановиться после N row group")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    prog_path = os.path.join(a.out, "progress.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {}
    emb = Embedder("cuda" if torch.cuda.is_available() else "cpu")
    t0, done_docs, done_groups = time.time(), 0, 0
    for f in sorted(glob.glob(os.path.join(FW, "*.parquet"))):
        pf = pq.ParquetFile(f)
        name = os.path.basename(f).replace(".parquet", "")
        path = os.path.join(a.out, name + ".npy")
        mode = "r+" if os.path.exists(path) else "w+"
        mm = np.lib.format.open_memmap(path, mode=mode, dtype=np.float16, shape=(pf.metadata.num_rows, DIM))
        row = 0
        for rg in range(pf.num_row_groups):
            m = pf.metadata.row_group(rg).num_rows
            if rg >= prog.get(name, 0):
                texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
                order = sorted(range(m), key=lambda i: len(texts[i]))  # похожие длины в батче — меньше паддинга
                e = emb([texts[i][:6000] for i in order])  # 512 токенов e5 заведомо короче 6000 символов
                out = np.empty((m, DIM), dtype=np.float16)
                out[order] = e.numpy().astype(np.float16)
                mm[row:row + m] = out
                mm.flush()
                prog[name] = rg + 1
                json.dump(prog, open(prog_path + ".tmp", "w"))
                os.replace(prog_path + ".tmp", prog_path)
                done_docs += m
                done_groups += 1
                if done_groups % 20 == 0:
                    print(f"{name} rg {rg + 1}/{pf.num_row_groups}  {done_docs / (time.time() - t0):.0f} док/с",
                          flush=True)
                if a.max_groups and done_groups >= a.max_groups:
                    print(f"стоп по --max_groups: {done_docs} док за {time.time() - t0:.0f} с")
                    return
            row += m
    print("готово")


if __name__ == "__main__":
    main()
