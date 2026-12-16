"""
Дедупликация ru110 (CPU, один процесс): точные дубликаты документов, дубли 64-токенных чанков,
near-dup (MinHash 128 по 5-граммам, LSH 16x8, проверка точным Jaccard) на фиксированной 10 % выборке,
контаминация val/train. Источник только читается; результат пишется в отдельный пустой каталог.

Документы: токены uint16, каждый заканчивается EOT (prepare_ru110.py дописывает eos к каждому документу).

Запуск из nanoGPT/:
  .venv/bin/python arch/dedup_ru110.py --src data/ru110_clean --out data/ru110_dedup
  .venv/bin/python arch/dedup_ru110.py --src data/ru110_clean --out /tmp/x --limit_tokens 200e6   # префикс
"""
import argparse
import hashlib
import json
import math
import os
import resource
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

CH = 64            # длина чанка
SH = 5             # длина шингла (токенов)
NPERM = 128        # MinHash-перестановок
BANDS, ROWS = 16, 8
PAIR_CAP = 32      # в LSH-корзине размера m сравниваем каждого с первыми PAIR_CAP членами
SAMPLE_SEED = 0x5EED_A4
Z95 = 1.959963984540054
C1, C2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
GOLD = np.uint64(0x9E3779B97F4A7C15)


def eot_id(tokenizer_path):
    """id <|endoftext|> прямо из tokenizer.json (без библиотеки tokenizers)."""
    t = json.load(open(tokenizer_path, encoding="utf-8"))
    for a in t.get("added_tokens", []):
        if a["content"] == "<|endoftext|>":
            return int(a["id"])
    raise SystemExit(f"{tokenizer_path}: нет <|endoftext|>")


def mix64(x):
    """splitmix64-финализатор, векторно; uint64 переполняется по модулю 2^64."""
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = x ^ (x >> np.uint64(30))
        x = x * C1
        x = x ^ (x >> np.uint64(27))
        x = x * C2
        x = x ^ (x >> np.uint64(31))
    return x


def hash_rows64(w, salt):
    """Хэш строк матрицы uint64 (n, k) цепочкой mix64."""
    h = mix64(w[:, 0] ^ np.uint64(salt))
    for j in range(1, w.shape[1]):
        h = mix64(h ^ w[:, j])
    return h


def ranges_index(starts, lens):
    """Плоский индекс всех позиций отрезков [starts[i], starts[i]+lens[i])."""
    lens = np.asarray(lens, dtype=np.int64)
    tot = int(lens.sum())
    if tot == 0:
        return np.zeros(0, dtype=np.int64)
    offs = np.cumsum(lens) - lens
    return np.arange(tot, dtype=np.int64) - np.repeat(offs, lens) + np.repeat(np.asarray(starts, np.int64), lens)


def shingle_hashes(buf, pos):
    """Хэши 5-граммов, начинающихся в позициях pos (4 токена упаковываются без потерь, 5-й домешивается)."""
    m = buf[pos[:, None] + np.arange(SH)].astype(np.uint64)
    w = m[:, 0] | (m[:, 1] << np.uint64(16)) | (m[:, 2] << np.uint64(32)) | (m[:, 3] << np.uint64(48))
    return mix64(mix64(w ^ GOLD) ^ m[:, 4])


def perms(seed=12345):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2**63, size=NPERM, dtype=np.uint64) * np.uint64(2) + np.uint64(1)  # нечётные
    b = rng.integers(0, 2**63, size=NPERM, dtype=np.uint64)
    return a, b


PA, PB = perms()


def minhash(sh, seg, nseg, slice_rows=65536):
    """MinHash-подписи (nseg, 128) uint32: sh — хэши шинглов, seg — номер документа (неубывающий)."""
    sig = np.full((nseg, NPERM), np.iinfo(np.uint32).max, dtype=np.uint32)
    for a in range(0, len(sh), slice_rows):
        s, d = sh[a:a + slice_rows], seg[a:a + slice_rows]
        with np.errstate(over="ignore"):
            h = ((s[:, None] * PA[None, :] + PB[None, :]) >> np.uint64(32)).astype(np.uint32)
        st = np.concatenate([[0], np.flatnonzero(np.diff(d)) + 1])
        mins = np.minimum.reduceat(h, st, axis=0)
        ids = d[st]
        sig[ids] = np.minimum(sig[ids], mins)
    return sig


def sample_mask(gidx, mod):
    """Фиксированная выборка: hash(индекс документа) % mod == 0 (не зависит от длины префикса)."""
    if mod <= 1:
        return np.ones(len(gidx), dtype=bool)
    return mix64(np.asarray(gidx, np.uint64) ^ np.uint64(SAMPLE_SEED)) % np.uint64(mod) == 0


def read_tokens(f, start, count):
    f.seek(int(start) * 2)
    return np.fromfile(f, dtype=np.uint16, count=int(count))


def doc_blocks(path, n_tokens, eot, block_tokens):
    """Потоково: (base, buf, starts, clens, has_eot) только для целых документов блока.
    Хвост без EOT в самом конце диапазона — последний документ без EOT."""
    pos, bt = 0, block_tokens
    with open(path, "rb") as f:
        while pos < n_tokens:
            cnt = min(bt, n_tokens - pos)
            buf = read_tokens(f, pos, cnt)
            last = pos + cnt >= n_tokens
            e = np.flatnonzero(buf == eot)
            if len(e) == 0 and not last:
                bt *= 2  # документ длиннее блока
                continue
            if last:
                use = cnt
            else:
                use = int(e[-1]) + 1
                buf = buf[:use]
            starts = np.concatenate([[0], e[:-1] + 1]) if len(e) else np.zeros(0, np.int64)
            ends = e
            if last and (len(e) == 0 or e[-1] + 1 < use):
                starts = np.append(starts, (e[-1] + 1) if len(e) else 0)
                ends = np.append(ends, use)
                has = np.ones(len(starts), dtype=bool)
                has[-1] = False
            else:
                has = np.ones(len(starts), dtype=bool)
            starts = starts.astype(np.int64)
            yield pos, buf, starts, (ends - starts).astype(np.int64), has
            pos += use
            bt = block_tokens


def scan(path, n_tokens, eot, block_tokens, near_mod, chunks=True, log=None):
    """Один проход: границы документов, blake2b-64, хэши 64-чанков, MinHash выборки."""
    D = {k: [] for k in ("start", "clen", "has", "hash", "ch_h", "ch_doc", "s_doc", "s_sig")}
    ndoc, short = 0, 0
    ar = np.arange(CH)
    t0 = time.time()
    for base, buf, st, cl, has in doc_blocks(path, n_tokens, eot, block_tokens):
        n = len(st)
        g = np.arange(ndoc, ndoc + n, dtype=np.int64)
        D["start"].append(st + base)
        D["clen"].append(cl)
        D["has"].append(has)
        hs = np.empty(n, dtype=np.uint64)
        mv = memoryview(buf).cast("B")
        for i in range(n):
            a = int(st[i]) * 2
            hs[i] = int.from_bytes(hashlib.blake2b(mv[a:a + int(cl[i]) * 2], digest_size=8).digest(), "little")
        D["hash"].append(hs)
        if chunks:
            nch = cl // CH
            cst = ranges_index(np.zeros(n, np.int64), nch) * CH + np.repeat(st, nch)
            cdoc = np.repeat(g, nch).astype(np.int32)  # экономия RSS на полном прогоне
            for a in range(0, len(cst), 1 << 20):
                m = np.ascontiguousarray(buf[cst[a:a + (1 << 20), None] + ar])
                D["ch_h"].append(hash_rows64(m.view(np.uint64), 0xC4))
            D["ch_doc"].append(cdoc)
        sel = sample_mask(g, near_mod)
        short += int((sel & (cl < SH)).sum())
        sel &= cl >= SH
        if sel.any():
            ss, sc = st[sel], cl[sel]
            nsh = sc - SH + 1
            pos = ranges_index(ss, nsh)
            seg = np.repeat(np.arange(len(ss)), nsh)
            sh = np.empty(len(pos), dtype=np.uint64)
            for a in range(0, len(pos), 1 << 21):
                sh[a:a + (1 << 21)] = shingle_hashes(buf, pos[a:a + (1 << 21)])
            D["s_doc"].append(g[sel])
            D["s_sig"].append(minhash(sh, seg, len(ss)))
        ndoc += n
        if log:
            log(f"  {path}: {base + len(buf):,} / {n_tokens:,} ток., {ndoc:,} док., {time.time() - t0:.0f} с")
    out = {}
    for k, v in D.items():
        if k == "s_sig":
            out[k] = np.concatenate(v) if v else np.zeros((0, NPERM), np.uint32)
        elif k in ("hash", "ch_h"):
            out[k] = np.concatenate(v) if v else np.zeros(0, np.uint64)
        elif k == "has":
            out[k] = np.concatenate(v) if v else np.zeros(0, bool)
        else:
            out[k] = np.concatenate(v) if v else np.zeros(0, np.int64)
    out["span"] = out["clen"] + out["has"]
    out["sample_short_skipped"] = short
    return out


def exact_dups(path, S):
    """Точные дубликаты: первое вхождение остаётся; каждый дубликат сверяется побайтно с представителем."""
    h = S["hash"]
    n = len(h)
    order = np.argsort(h, kind="stable")
    hs = h[order]
    first = np.ones(n, dtype=bool)
    first[1:] = hs[1:] != hs[:-1]
    grp = np.cumsum(first) - 1
    rep_sorted = order[np.flatnonzero(first)][grp]
    rep = np.empty(n, dtype=np.int64)
    rep[order] = rep_sorted
    cand = np.flatnonzero(rep != np.arange(n))
    collisions = 0
    with open(path, "rb") as f:
        for i in cand:
            r = rep[i]
            if S["clen"][i] != S["clen"][r] or not np.array_equal(
                    read_tokens(f, S["start"][i], S["clen"][i]), read_tokens(f, S["start"][r], S["clen"][r])):
                rep[i] = i  # коллизия 64-бит хэша: не дубликат
                collisions += 1
    keep = rep == np.arange(n)
    return keep, rep, collisions


def dup_frac(h):
    if len(h) == 0:
        return 0.0, 0
    u = np.unique(h).size
    return (len(h) - u) / len(h), int(u)


def wilson(x, n):
    if n == 0:
        return [None, None]
    p = x / n
    d = 1 + Z95 ** 2 / n
    c = (p + Z95 ** 2 / (2 * n)) / d
    hw = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n)) / d
    return [max(0.0, c - hw), min(1.0, c + hw)]


def band_keys(sig, b):
    w = np.ascontiguousarray(sig[:, b * ROWS:(b + 1) * ROWS]).view(np.uint64)
    return hash_rows64(w, 0xB0 + b)


def lsh_pairs(sig):
    """Кандидатные пары (i<j) внутри выборки по 16 полосам; большие корзины — звезда к первым PAIR_CAP."""
    out = []
    n = len(sig)
    for b in range(BANDS):
        k = band_keys(sig, b)
        o = np.argsort(k, kind="stable")
        ks = k[o]
        br = np.flatnonzero(np.diff(ks)) + 1
        bounds = np.concatenate([[0], br, [n]])
        sizes = np.diff(bounds)
        for gi in np.flatnonzero(sizes >= 2):
            mem = np.sort(o[bounds[gi]:bounds[gi + 1]])
            for t in range(min(PAIR_CAP, len(mem) - 1)):
                j = mem[t + 1:]
                out.append(mem[t] * n + j)
    if not out:
        return np.zeros((0, 2), np.int64)
    c = np.unique(np.concatenate(out))
    return np.stack([c // n, c % n], axis=1)


class ShingleSets:
    """Множества хэшей шинглов документа (читаются из файла по требованию, небольшой кэш)."""

    def __init__(self, path, S, cap=4096):
        self.f, self.S, self.cache, self.cap = open(path, "rb"), S, {}, cap

    def get(self, g):
        if g not in self.cache:
            if len(self.cache) >= self.cap:
                self.cache.pop(next(iter(self.cache)))
            t = read_tokens(self.f, self.S["start"][g], self.S["clen"][g])
            self.cache[g] = np.unique(shingle_hashes(t, np.arange(len(t) - SH + 1)))
        return self.cache[g]

    def close(self):
        self.f.close()


def jaccard(a, b):
    i = np.intersect1d(a, b, assume_unique=True).size
    return i / (a.size + b.size - i)


def near_dups(path, S, rep, thr):
    """Near-dup внутри выборки: доля документов выборки, у которых есть партнёр в выборке с J >= thr."""
    sig, sd = S["s_sig"], S["s_doc"]
    ns = len(sd)
    pairs = lsh_pairs(sig)
    sets = ShingleSets(path, S)
    has = np.zeros(ns, dtype=bool)
    has_ne = np.zeros(ns, dtype=bool)
    conf, conf_exact, cp = 0, 0, []
    for i, j in pairs:
        gi, gj = sd[i], sd[j]
        if rep[gi] == rep[gj]:
            jj, ex = 1.0, True
        else:
            jj, ex = jaccard(sets.get(gi), sets.get(gj)), False
        if jj >= thr:
            conf += 1
            conf_exact += ex
            cp.append((int(gi), int(gj)))
            has[i] = has[j] = True
            if not ex:
                has_ne[i] = has_ne[j] = True
    sets.close()
    return {"sample_docs": ns, "candidate_pairs": int(len(pairs)), "confirmed_pairs": conf,
            "confirmed_pairs_exact_identical": conf_exact, "has": has, "has_nonexact": has_ne, "pairs": cp}


def val_near(vpath, V, tpath, T, thr):
    """Val-документы против LSH-индекса train-выборки, подтверждение точным Jaccard."""
    ts, tsd = T["s_sig"], T["s_doc"]
    vs, vsd = V["s_sig"], V["s_doc"]
    if len(ts) == 0 or len(vs) == 0:
        return np.zeros(len(vsd), bool), 0
    cand = []
    for b in range(BANDS):
        tk, vk = band_keys(ts, b), band_keys(vs, b)
        o = np.argsort(tk, kind="stable")
        tks = tk[o]
        lo, hi = np.searchsorted(tks, vk, "left"), np.searchsorted(tks, vk, "right")
        for i in np.flatnonzero(hi > lo):
            for t in o[lo[i]:min(hi[i], lo[i] + PAIR_CAP)]:
                cand.append(int(i) * len(ts) + int(t))
    cand = np.unique(np.asarray(cand, dtype=np.int64))
    vset, tset = ShingleSets(vpath, V), ShingleSets(tpath, T)
    hit = np.zeros(len(vsd), bool)
    for c in cand:
        i, t = divmod(int(c), len(ts))
        if not hit[i] and jaccard(vset.get(vsd[i]), tset.get(tsd[t])) >= thr:
            hit[i] = True
    vset.close()
    tset.close()
    return hit, int(len(cand))


def val_exact(vpath, V, tpath, T):
    """Val-документы, побайтно совпадающие с каким-либо train-документом."""
    th = T["hash"]
    o = np.argsort(th, kind="stable")
    ths = th[o]
    pos = np.searchsorted(ths, V["hash"])
    hit = np.zeros(len(V["hash"]), bool)
    with open(vpath, "rb") as fv, open(tpath, "rb") as ft:
        for i in np.flatnonzero((pos < len(ths)) & (ths[np.minimum(pos, len(ths) - 1)] == V["hash"])):
            vt = read_tokens(fv, V["start"][i], V["clen"][i])
            p = pos[i]
            while p < len(ths) and ths[p] == V["hash"][i]:
                g = o[p]
                if T["clen"][g] == V["clen"][i] and np.array_equal(read_tokens(ft, T["start"][g], T["clen"][g]), vt):
                    hit[i] = True
                    break
                p += 1
    return hit


def write_kept(path, out_path, S, keep, n_tokens, io_tokens=1 << 25):
    """Пишет сохранённые документы (с их EOT) в исходном порядке; возвращает (токенов, sha256)."""
    sha = hashlib.sha256()
    written = 0
    # непрерывные серии сохранённых документов -> отрезки файла
    k = keep.astype(np.int8)
    d = np.diff(np.concatenate([[0], k, [0]]))
    a_idx, b_idx = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    with open(path, "rb") as f, open(out_path, "wb") as fo:
        for a, b in zip(a_idx, b_idx):
            s, e = int(S["start"][a]), int(S["start"][b] + S["span"][b])
            while s < e:
                t = read_tokens(f, s, min(io_tokens, e - s))
                bb = t.tobytes()
                fo.write(bb)
                sha.update(bb)
                written += len(t)
                s += len(t)
    return written, sha.hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def src_stat(src):
    return {fn: [os.path.getsize(os.path.join(src, fn)), os.stat(os.path.join(src, fn)).st_mtime_ns]
            for fn in sorted(os.listdir(src))}


def check_out(src, out):
    if os.path.realpath(out) == os.path.realpath(src):
        raise SystemExit(f"--out совпадает с источником: {out}")
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        raise SystemExit(f"--out существует и не пустой каталог: {out}")


def run(src, out, eot, limit_tokens=0, near_mod=10, thr=0.8, block_tokens=1 << 25, log=print):
    check_out(src, out)
    t0 = time.time()
    st0 = src_stat(src)
    tpath, vpath = os.path.join(src, "train.bin"), os.path.join(src, "val.bin")
    n_all = os.path.getsize(tpath) // 2
    n = n_all
    if limit_tokens and limit_tokens < n_all:
        # префикс обрезается по последнему EOT, чтобы не было частичного документа
        with open(tpath, "rb") as f:
            lo = max(0, int(limit_tokens) - (1 << 22))
            t = read_tokens(f, lo, int(limit_tokens) - lo)
        e = np.flatnonzero(t == eot)
        if len(e) == 0:
            raise SystemExit("в последних 4M токенах префикса нет EOT")
        n = lo + int(e[-1]) + 1
    nv = os.path.getsize(vpath) // 2
    tm = {}
    T = scan(tpath, n, eot, block_tokens, near_mod, chunks=True, log=log)
    tm["scan_train_s"] = time.time() - t0
    t1 = time.time()
    V = scan(vpath, nv, eot, block_tokens, 1, chunks=False, log=log)
    tm["scan_val_s"] = time.time() - t1
    t1 = time.time()
    keep, rep, coll = exact_dups(tpath, T)
    tm["exact_s"] = time.time() - t1
    t1 = time.time()
    ch_all, _ = dup_frac(T["ch_h"])
    ch_kept, _ = dup_frac(T["ch_h"][keep[T["ch_doc"]]]) if len(T["ch_h"]) else (0.0, 0)
    tm["chunk_s"] = time.time() - t1
    t1 = time.time()
    nd = near_dups(tpath, T, rep, thr)
    tm["near_s"] = time.time() - t1
    t1 = time.time()
    v_ex = val_exact(vpath, V, tpath, T)
    v_nr, v_cand = val_near(vpath, V, tpath, T, thr)
    tm["val_s"] = time.time() - t1
    t1 = time.time()
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, "train.bin.tmp")
    wrote, sha_train = write_kept(tpath, tmp, T, keep, n)
    os.replace(tmp, os.path.join(out, "train.bin"))
    shutil.copyfile(vpath, os.path.join(out, "val.bin"))
    sha_val = sha256_file(os.path.join(out, "val.bin"))
    tm["write_s"] = time.time() - t1

    ndoc = len(keep)
    removed_docs = int((~keep).sum())
    removed_tok = int(T["span"][~keep].sum())
    kept_tok = int(T["span"][keep].sum())
    ns = nd["sample_docs"]
    x, xne = int(nd["has"].sum()), int(nd["has_nonexact"].sum())
    nvd = len(V["hash"])
    stats = {"source": os.path.relpath(os.path.realpath(src), ROOT), "eot_id": eot, "limit_tokens": int(limit_tokens),
             "train_tokens_in": int(n), "train_docs_in": ndoc, "train_tokens_out": kept_tok,
             "train_docs_out": int(keep.sum()), "removed_docs": removed_docs, "removed_tokens": removed_tok,
             "val_tokens": int(nv), "val_docs": nvd, "sha256_train": sha_train, "sha256_val": sha_val}
    if not (wrote == kept_tok and kept_tok + removed_tok == n and int(T["span"].sum()) == n):
        raise SystemExit(f"учёт токенов не сходится: wrote={wrote} kept={kept_tok} removed={removed_tok} n={n}")
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    pairs_all = ndoc * (ndoc - 1) / 2
    pairs_s = ns * (ns - 1) / 2
    rep_ = {
        "stats": stats,
        "token_accounting": {"in": int(n), "kept": kept_tok, "removed": removed_tok, "written": wrote,
                             "balanced": True},
        "exact_doc": {"method": "blake2b-64 по байтам токенов документа (без EOT), все документы; каждый дубликат"
                                " побайтно сверен с первым вхождением; оставлено первое вхождение, порядок сохранён",
                      "docs": ndoc, "dup_docs": removed_docs, "dup_tokens_incl_eot": removed_tok,
                      "dup_doc_frac": removed_docs / max(ndoc, 1), "dup_token_frac": removed_tok / max(n, 1),
                      "hash_collisions": coll, "empty_docs": int((T["clen"] == 0).sum())},
        "chunk64": {"method": "непересекающиеся 64-токенные чанки, выровненные от начала документа, только полные;"
                              " 64-бит хэш; доля = (чанков - уникальных)/чанков, т.е. повторы ранее встреченного чанка",
                    "chunks": int(len(T["ch_h"])), "dup_frac_all_docs": ch_all,
                    "dup_frac_after_exact_doc_dedup": ch_kept},
        "near_dup_sample": {
            "method": f"выборка: mix64(индекс документа ^ seed) % {near_mod} == 0, документы >= {SH} токенов;"
                      f" MinHash {NPERM} по {SH}-граммам токенов, LSH {BANDS}x{ROWS}, пары-кандидаты подтверждены точным"
                      f" Jaccard множеств шинглов >= {thr}; партнёр ищется только внутри выборки"
                      f" (для корпуса это нижняя оценка); CI — Wilson 95 % (биномиальный)",
            "sample_docs": ns, "sample_short_skipped": T["sample_short_skipped"],
            "candidate_pairs": nd["candidate_pairs"], "confirmed_pairs": nd["confirmed_pairs"],
            "confirmed_pairs_exact_identical": nd["confirmed_pairs_exact_identical"],
            "confirmed_pair_doc_ids": nd["pairs"][:1000],
            "docs_with_partner": x, "near_dup_rate": x / ns if ns else None, "near_dup_ci": wilson(x, ns),
            "docs_with_nonexact_partner": xne, "near_dup_rate_nonexact": xne / ns if ns else None,
            "near_dup_ci_nonexact": wilson(xne, ns),
            "est_corpus_near_pairs": nd["confirmed_pairs"] * pairs_all / pairs_s if pairs_s else None,
            "est_corpus_near_pairs_note": "оценка = подтверждённых пар * C(N,2)/C(n,2) (пары попадают в выборку"
                                          " с вероятностью ~(n/N)^2)"},
        "val_contamination": {
            "val_docs": nvd, "exact_docs": int(v_ex.sum()),
            "exact_tokens": int(V["span"][v_ex].sum()),
            "exact_method": "blake2b-64 val-документа против всех train-документов + побайтная сверка",
            "near_docs_vs_train_sample": int(v_nr.sum()), "near_candidates": v_cand,
            "near_method": f"val (все документы >= {SH} ток.) против LSH-индекса train-выборки 1/{near_mod},"
                           f" Jaccard >= {thr}; документ с одним train-партнёром попадает с вероятностью ~1/{near_mod},"
                           " это оценка снизу",
            "flag": bool(v_ex.sum() > 0)},
        "params": {"chunk": CH, "shingle": SH, "nperm": NPERM, "bands": BANDS, "rows": ROWS, "pair_cap": PAIR_CAP,
                   "near_mod": near_mod, "jaccard_thr": thr, "block_tokens": block_tokens},
        "timing_s": {k: round(v, 2) for k, v in tm.items()} | {"total": round(time.time() - t0, 2)},
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "source_unchanged": src_stat(src) == st0,
    }
    with open(os.path.join(out, "dedup_report.json"), "w") as f:
        json.dump(rep_, f, indent=1, ensure_ascii=False)
    if not rep_["source_unchanged"]:
        raise SystemExit("источник изменился во время работы!")
    return rep_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "..", "data", "ru110_clean"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer_ru", "tokenizer.json"))
    ap.add_argument("--limit_tokens", type=float, default=0, help="только префикс train (по последнему EOT)")
    ap.add_argument("--near_mod", type=int, default=10, help="выборка near-dup 1/near_mod документов")
    ap.add_argument("--jaccard", type=float, default=0.8)
    ap.add_argument("--block_tokens", type=int, default=1 << 25)
    ap.add_argument("--max_as_gb", type=float, default=0, help="жёсткий предел виртуальной памяти (0 = нет)")
    a = ap.parse_args()
    if a.max_as_gb:
        lim = int(a.max_as_gb * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    eot = eot_id(a.tokenizer)

    def log(s):
        print(s, flush=True)

    log(f"pid {os.getpid()} src={a.src} out={a.out} eot={eot} limit={a.limit_tokens:.0f}")
    r = run(a.src, a.out, eot, int(a.limit_tokens), a.near_mod, a.jaccard, a.block_tokens, log)
    log(json.dumps({k: r[k] for k in ("stats", "exact_doc", "chunk64", "val_contamination", "timing_s",
                                      "peak_rss_gb")}, ensure_ascii=False))
    nds = r["near_dup_sample"]
    log(json.dumps({k: nds[k] for k in ("sample_docs", "near_dup_rate", "near_dup_ci", "near_dup_rate_nonexact")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
