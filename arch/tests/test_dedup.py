"""Синтетические тесты dedup_ru110 (CPU, без torch): посаженные дубликаты, учёт токенов, детерминизм."""
import hashlib
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dedup_ru110 as dd  # noqa: E402

EOT = 0


def jload(p):
    with open(p) as f:
        return json.load(f)


def rbytes(p):
    with open(p, "rb") as f:
        return f.read()


def shingle_set(t):
    return set(tuple(t[i:i + dd.SH]) for i in range(len(t) - dd.SH + 1))


def true_j(a, b):
    sa, sb = shingle_set(a), shingle_set(b)
    return len(sa & sb) / len(sa | sb)


def mutate(rng, d, r):
    """r замен токенов, разнесённых минимум на SH позиций."""
    d = d.copy()
    pos = rng.choice(np.arange(10, len(d) - 10, dd.SH + 1), size=r, replace=False)
    d[pos] = rng.integers(4, 32768, size=r)
    return d


def build(root, seed=0, tail=False):
    """train/val с посаженными точными и почти-дубликатами; возвращает метаданные посадки."""
    rng = np.random.default_rng(seed)
    docs = [rng.integers(4, 32768, size=int(rng.integers(30, 600))).astype(np.uint16) for _ in range(500)]
    docs += [np.zeros(0, np.uint16), np.arange(1, 4, dtype=np.uint16)]  # пустой и короткий документы
    near = []
    for _ in range(100):
        a = rng.integers(4, 32768, size=400).astype(np.uint16)
        b = mutate(rng, a, 4)
        ia = len(docs)
        docs.append(a)
        docs.insert(int(rng.integers(ia + 1, len(docs) + 1)), b)
        near.append((a, b))
    dup_src = rng.choice(500, size=30, replace=False)
    for k, s in enumerate(dup_src):
        docs.append(docs[s].copy())
        if k < 3:
            docs.append(docs[s].copy())  # тройные копии
    # перемешиваем порядок вставки дубликатов, но не раньше оригинала: добавлены в конец — порядок сохранён
    train = np.concatenate([np.append(d, np.uint16(EOT)) for d in docs])
    if tail:
        train = np.append(train, rng.integers(4, 32768, size=50).astype(np.uint16))
    vdocs = [rng.integers(4, 32768, size=300).astype(np.uint16) for _ in range(20)]
    vdocs += [docs[i].copy() for i in (5, 6, 7, 8, 9)]   # 5 точных совпадений с train
    vdocs += [mutate(rng, near[i][0], 3) for i in range(3)]  # 3 почти-совпадения
    vdocs = [d for d in vdocs if len(d) >= dd.SH]
    val = np.concatenate([np.append(d, np.uint16(EOT)) for d in vdocs])
    src = os.path.join(root, "src")
    os.makedirs(src)
    train.tofile(os.path.join(src, "train.bin"))
    val.tofile(os.path.join(src, "val.bin"))
    return src, docs, near, train


def expected_dups(docs):
    seen, dup = {}, []
    for i, d in enumerate(docs):
        k = d.tobytes()
        if k in seen:
            dup.append(i)
        else:
            seen[k] = i
    return dup


class TestDedup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.src, cls.docs, cls.near, cls.train = build(cls.tmp.name)
        cls.out = os.path.join(cls.tmp.name, "out1")
        cls.rep = dd.run(cls.src, cls.out, EOT, near_mod=1, block_tokens=997, log=None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exact_precision_recall(self):
        exp = expected_dups(self.docs)
        S = dd.scan(os.path.join(self.src, "train.bin"), len(self.train), EOT, 997, 1)
        keep, rep, coll = dd.exact_dups(os.path.join(self.src, "train.bin"), S)
        self.assertEqual(sorted(np.flatnonzero(~keep).tolist()), exp)  # precision = recall = 1.0
        self.assertEqual(self.rep["exact_doc"]["dup_docs"], len(exp))
        self.assertEqual(len(exp), 33)
        self.assertEqual(coll, 0)

    def test_planted_near_j(self):
        for a, b in self.near:
            self.assertGreaterEqual(true_j(a, b), 0.85)

    def test_near_recall_and_precision(self):
        S = dd.scan(os.path.join(self.src, "train.bin"), len(self.train), EOT, 997, 1)
        keep, rep, _ = dd.exact_dups(os.path.join(self.src, "train.bin"), S)
        nd = dd.near_dups(os.path.join(self.src, "train.bin"), S, rep, 0.8)
        key = {d.tobytes(): i for i, d in reversed(list(enumerate(self.docs)))}
        found = set(map(tuple, map(sorted, nd["pairs"])))
        planted = {tuple(sorted((key[a.tobytes()], key[b.tobytes()]))) for a, b in self.near}
        recall = len(planted & found) / len(planted)
        print(f"\n  near recall {recall:.3f} ({len(planted & found)}/{len(planted)}), extra exact pairs {len(found - planted)}")
        self.assertGreaterEqual(recall, 0.95)
        # всё найденное: либо посаженная near-пара, либо точные копии
        for i, j in found - planted:
            self.assertTrue(np.array_equal(self.docs[i], self.docs[j]), (i, j))
        for i, j in found:
            self.assertGreaterEqual(true_j(self.docs[i], self.docs[j]), 0.8)

    def test_token_accounting_and_content(self):
        exp = set(expected_dups(self.docs))
        kept = np.concatenate([np.append(d, np.uint16(EOT)) for i, d in enumerate(self.docs) if i not in exp])
        got = np.fromfile(os.path.join(self.out, "train.bin"), dtype=np.uint16)
        self.assertTrue(np.array_equal(got, kept))
        ta = self.rep["token_accounting"]
        self.assertEqual(ta["kept"] + ta["removed"], len(self.train))
        self.assertEqual(ta["written"], len(kept))
        st = jload(os.path.join(self.out, "stats.json"))
        self.assertEqual(st["train_tokens_out"], len(kept))
        self.assertEqual(st["sha256_train"], hashlib.sha256(kept.tobytes()).hexdigest())

    def test_val_copy_and_contamination(self):
        a = rbytes(os.path.join(self.src, "val.bin"))
        b = rbytes(os.path.join(self.out, "val.bin"))
        self.assertEqual(a, b)
        vc = self.rep["val_contamination"]
        self.assertEqual(vc["exact_docs"], 5)
        self.assertTrue(vc["flag"])
        self.assertEqual(vc["near_docs_vs_train_sample"], 8)  # 5 точных (J=1) + 3 почти

    def test_deterministic(self):
        out2 = os.path.join(self.tmp.name, "out2")
        dd.run(self.src, out2, EOT, near_mod=1, block_tokens=4096, log=None)
        for fn in ("train.bin", "val.bin", "stats.json"):
            self.assertEqual(dd.sha256_file(os.path.join(self.out, fn)), dd.sha256_file(os.path.join(out2, fn)), fn)
        r2 = jload(os.path.join(out2, "dedup_report.json"))
        self.assertEqual(r2["near_dup_sample"]["confirmed_pairs"], self.rep["near_dup_sample"]["confirmed_pairs"])

    def test_refuse_out(self):
        with self.assertRaises(SystemExit):
            dd.run(self.src, self.src, EOT, log=None)
        with self.assertRaises(SystemExit):
            dd.run(self.src, self.out, EOT, log=None)  # непустой

    def test_source_unchanged(self):
        self.assertTrue(self.rep["source_unchanged"])

    def test_prefix_and_sample_stability(self):
        out3 = os.path.join(self.tmp.name, "out3")
        r = dd.run(self.src, out3, EOT, limit_tokens=len(self.train) // 2, near_mod=3, block_tokens=997, log=None)
        n = r["stats"]["train_tokens_in"]
        self.assertLessEqual(n, len(self.train) // 2)
        self.assertEqual(self.train[n - 1], EOT)
        self.assertEqual(r["token_accounting"]["kept"] + r["token_accounting"]["removed"], n)
        g = np.arange(1000)
        self.assertTrue(np.array_equal(dd.sample_mask(g[:400], 10), dd.sample_mask(g, 10)[:400]))
        self.assertAlmostEqual(dd.sample_mask(np.arange(100000), 10).mean(), 0.1, delta=0.005)

    def test_tail_without_eot(self):
        with tempfile.TemporaryDirectory() as t:
            src, docs, _, train = build(t, seed=1, tail=True)
            r = dd.run(src, os.path.join(t, "o"), EOT, near_mod=1, block_tokens=1500, log=None)
            self.assertEqual(r["stats"]["train_docs_in"], len(docs) + 1)
            got = np.fromfile(os.path.join(t, "o", "train.bin"), dtype=np.uint16)
            self.assertTrue(np.array_equal(got[-50:], train[-50:]))

    def test_minhash_slicing_and_wilson(self):
        rng = np.random.default_rng(0)
        sh = rng.integers(0, 2**63, size=5000, dtype=np.uint64)
        seg = np.sort(rng.integers(0, 7, size=5000))
        seg = np.searchsorted(np.unique(seg), seg)
        nseg = int(seg.max()) + 1
        self.assertTrue(np.array_equal(dd.minhash(sh, seg, nseg, 97), dd.minhash(sh, seg, nseg, 1 << 16)))
        lo, hi = dd.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=4)
        self.assertAlmostEqual(hi, 0.7634, places=4)
        self.assertAlmostEqual(dd.wilson(0, 10)[1], 0.2775, places=4)


if __name__ == "__main__":
    unittest.main()
