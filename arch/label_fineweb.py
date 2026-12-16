"""
Разметка всего FineWeb-2 ru кластерами: эмбеддинги из embed_fineweb.py + центроиды из analyze_clusters.py.
Пишет <файл>.npy (int16, номер кластера на документ; -1 — эмбеддинг ещё не посчитан) в --out
и печатает долю документов в кластерах --drop.

Запуск из nanoGPT/:  .venv/bin/python arch/label_fineweb.py --drop=17,57,...
"""
import argparse
import glob
import json
import os

import numpy as np
import pyarrow.parquet as pq
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FW = os.path.abspath(os.path.join(HERE, "..", "data", "fineweb2_ru", "data", "rus_Cyrl", "train"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=os.path.join(HERE, "runs", "fineweb_emb"))
    ap.add_argument("--clusters", default=os.path.join(HERE, "runs", "fineweb_clusters_k200"))
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "fineweb_labels_k200"))
    ap.add_argument("--drop", default="")
    ap.add_argument("--partial", action="store_true", help="разрешить неполные эмбеддинги (для проверки)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    C = torch.from_numpy(np.load(os.path.join(a.clusters, "centroids.npy"))).float()
    prog = json.load(open(os.path.join(a.emb, "progress.json")))
    drop = [int(x) for x in a.drop.split(",") if x]
    tot = dropped = 0
    for f in sorted(glob.glob(os.path.join(FW, "*.parquet"))):
        pf = pq.ParquetFile(f)
        name = os.path.basename(f).replace(".parquet", "")
        done = prog.get(name, 0)
        if done < pf.num_row_groups and not a.partial:
            raise SystemExit(f"{name}: эмбеддинги готовы для {done}/{pf.num_row_groups} row group")
        n = sum(pf.metadata.row_group(i).num_rows for i in range(done))
        lab = np.full(pf.metadata.num_rows, -1, dtype=np.int16)
        if n:
            X = np.load(os.path.join(a.emb, name + ".npy"), mmap_mode="r")
            for i in range(0, n, 200_000):
                x = torch.from_numpy(np.ascontiguousarray(X[i:min(n, i + 200_000)])).float()
                lab[i:i + len(x)] = (x @ C.T).argmax(1).numpy()
        np.save(os.path.join(a.out, name + ".npy"), lab)
        tot += n
        dropped += int(np.isin(lab[:n], drop).sum())
        print(f"{name}: размечено {n} из {len(lab)}")
    print(f"всего размечено {tot}, в кластерах --drop: {dropped} ({dropped / max(1, tot) * 100:.2f}%)")
    json.dump({"labeled": tot, "drop": drop, "dropped": dropped}, open(os.path.join(a.out, "stats.json"), "w"))


if __name__ == "__main__":
    main()
