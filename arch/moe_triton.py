"""Эксперты MoE на Triton (по типу ScatterMoE): та же математика, что в MoE.forward, другая реализация.

Пары (токен, эксперт) отсортированы по эксперту; очередь каждого эксперта дополняется пустыми строками до кратного
BM (а не до куска 1024), блок из BM строк всегда принадлежит одному эксперту. Строки токенов собираются прямо при
загрузке в GEMM (без копии x×k), веса экспертов читаются на месте (без копии весов на каждый кусок), градиент весов
считается по эксперту последовательным проходом по его строкам — без атомарных сложений, результат воспроизводим.
Слагаемые k выходов токена складываются в FP32 сбором (как MoE._combine).

Слой целиком — пара custom_op (прямой и обратный проход), для torch.compile — непрозрачные операции с постоянными
формами (P = (N·k/BM + E)·BM строк). Только CUDA, bf16, активация relu² (modern).
"""
import torch
import triton
import triton.language as tl

BM = 128  # строк в блоке раскладки; очередь эксперта дополняется до кратного BM


SMEM = 99 * 1024  # общая память на SM у sm_120 (RTX 50xx)


def _gemm_cfgs():
    return [triton.Config({"BMc": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=s)
            for bm in (64, 128) for bn in (64, 128, 256) for bk in (32, 64, 128) for w in (4, 8) for s in (2, 3, 4)
            if (bm * bk + bk * bn) * 2 * s <= SMEM and bm * bn <= 128 * 256 and not (bm * bn >= 128 * 256 and w == 4)]


@triton.autotune(configs=_gemm_cfgs(), key=["NOUT", "K", "GATHER", "EPI", "WKMAJ", "QW"], reset_to_zero=["OUT2"], cache_results=True)
@triton.jit
def _ggemm(A, IDX, W, OUT, OUT2, AUX, GATE, BLK_E, NROWS, NOUT, K, s_am, s_we, s_wn, s_wk, s_om, s_o2, WS,
           GATHER: tl.constexpr, EPI: tl.constexpr, WKMAJ: tl.constexpr, QW: tl.constexpr, LB: tl.constexpr,
           BMc: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """acc[p, n] = Σ_k A[src(p), k] · W[e(p), n, k]; src(p) = IDX[p] (−1 → нулевая строка) или p.
    EPI 0: OUT = acc.  EPI 1 (прямой, первый слой): OUT = hpre = bf16(acc), OUT2 = bf16(relu(hpre)² · GATE[p]).
    EPI 2 (обратный, dHg = acc): AUX = hpre; OUT = bf16(acc · GATE[p] · 2·relu(hpre)),
    OUT2[p, pid_n] = Σ_n acc · relu(hpre)² (частичная сумма dgate по столбцам блока; FP32).
    QW (только генерация): W — int8, W[e, n, k] = q · WS[e, n]; q приводится к bf16 при загрузке, шкала — после свёртки."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BMc + tl.arange(0, BMc)
    rn = pid_n * BN + tl.arange(0, BN)
    r64 = rows[:, None].to(tl.int64)
    o_ptr = OUT + r64 * s_om + rn[None, :]
    nmask = rn[None, :] < NOUT
    if pid_m * BMc >= tl.load(NROWS):  # блоки за концом раскладки — нули
        z = tl.zeros((BMc, BN), dtype=OUT.dtype.element_ty)
        tl.store(o_ptr, z, mask=nmask)
        if EPI == 1:
            tl.store(OUT2 + r64 * s_o2 + rn[None, :], z, mask=nmask)
        if EPI == 2:
            tl.store(OUT2 + rows * s_o2 + pid_n, tl.zeros((BMc,), dtype=tl.float32))
        return
    e = tl.load(BLK_E + pid_m * BMc // LB).to(tl.int64)  # блок ядра лежит внутри одного блока раскладки
    if GATHER:
        src = tl.load(IDX + rows)
        valid = src >= 0
        src = tl.where(valid, src, 0)
    else:
        src = rows
        valid = rows >= 0
    rk = tl.arange(0, BK)
    a_ptr = A + src[:, None].to(tl.int64) * s_am + rk[None, :]
    w_ptr = W + e * s_we + rn[None, :] * s_wn + rk[:, None] * s_wk
    acc = tl.zeros((BMc, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = rk + k0
        a = tl.load(a_ptr, mask=valid[:, None] & (kk[None, :] < K), other=0.0)
        w = tl.load(w_ptr, mask=nmask & (kk[:, None] < K), other=0.0)
        if QW:
            w = w.to(a.dtype)
        acc = tl.dot(a, w, acc)
        a_ptr += BK
        w_ptr += BK * s_wk
    if QW:
        acc = acc * tl.load(WS + e * NOUT + rn, mask=rn < NOUT, other=0.0)[None, :]
    if EPI == 0:
        tl.store(o_ptr, acc.to(OUT.dtype.element_ty), mask=nmask)
    elif EPI == 1:
        hb = acc.to(OUT.dtype.element_ty)
        tl.store(o_ptr, hb, mask=nmask)
        g = tl.load(GATE + rows)
        hr = tl.maximum(hb.to(tl.float32), 0.0)
        tl.store(OUT2 + r64 * s_o2 + rn[None, :], (hr * hr * g[:, None]).to(OUT.dtype.element_ty), mask=nmask)
    else:
        hp = tl.load(AUX + r64 * s_om + rn[None, :], mask=nmask, other=0.0).to(tl.float32)
        act = tl.maximum(hp, 0.0)
        g = tl.load(GATE + rows)
        tl.store(o_ptr, (acc * g[:, None] * (2.0 * act)).to(OUT.dtype.element_ty), mask=nmask)
        tl.store(OUT2 + rows * s_o2 + pid_n, tl.sum(acc * act * act, axis=1))


@triton.jit
def _gsum(Y, POS, OUT, D, KP: tl.constexpr, BD: tl.constexpr):
    """OUT[n, :] = Σ_j Y[POS[n·KP + j], :] в FP32 (фиксированный порядок j)."""
    n = tl.program_id(0)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    cm = cols < D
    acc = tl.zeros((BD,), dtype=tl.float32)
    for j in tl.static_range(KP):
        r = tl.load(POS + n * KP + j).to(tl.int64)
        acc += tl.load(Y + r * D + cols, mask=cm, other=0.0).to(tl.float32)
    tl.store(OUT + n.to(tl.int64) * D + cols, acc.to(OUT.dtype.element_ty), mask=cm)


def _wgrad_cfgs():
    return [triton.Config({"BMW": bm, "BNW": bn, "BKW": bk}, num_warps=w, num_stages=s)
            for bm in (64, 128) for bn in (64, 128, 256) for bk in (32, 64, 128) for w in (4, 8) for s in (2, 3, 4)
            if (bm * bk + bk * bn) * 2 * s <= SMEM and bm * bn <= 128 * 256 and not (bm * bn >= 128 * 256 and w == 4)]


@triton.autotune(configs=_wgrad_cfgs(), key=["M", "N", "LG", "RG"], cache_results=True)
@triton.jit
def _wgrad(L, LIDX, R, RIDX, OUT, ESTART, EEND, M, N, s_l, s_r, s_oe, s_om,
           LG: tl.constexpr, RG: tl.constexpr, BMW: tl.constexpr, BNW: tl.constexpr, BKW: tl.constexpr):
    """OUT[e, m, n] = Σ_{p ∈ строки эксперта e} L[lsrc(p), m] · R[rsrc(p), n]; порядок сложения фиксирован."""
    e = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    p0 = tl.load(ESTART + e)
    p1 = tl.load(EEND + e)
    rm = pid_m * BMW + tl.arange(0, BMW)
    rn = pid_n * BNW + tl.arange(0, BNW)
    rk = tl.arange(0, BKW)
    acc = tl.zeros((BMW, BNW), dtype=tl.float32)
    for p in range(p0, p1, BKW):
        rows = p + rk
        inr = rows < p1
        if LG:
            li = tl.load(LIDX + rows, mask=inr, other=-1)
            lv = li >= 0
            li = tl.where(lv, li, 0)
        else:
            li = rows
            lv = inr
        if RG:
            ri = tl.load(RIDX + rows, mask=inr, other=-1)
            rv = ri >= 0
            ri = tl.where(rv, ri, 0)
        else:
            ri = rows
            rv = inr
        lt = tl.load(L + li[:, None].to(tl.int64) * s_l + rm[None, :], mask=lv[:, None] & (rm[None, :] < M), other=0.0)
        rt = tl.load(R + ri[:, None].to(tl.int64) * s_r + rn[None, :], mask=rv[:, None] & (rn[None, :] < N), other=0.0)
        acc = tl.dot(tl.trans(lt), rt, acc)
    o_ptr = OUT + e.to(tl.int64) * s_oe + rm[:, None] * s_om + rn[None, :]
    tl.store(o_ptr, acc.to(OUT.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def ggemm(a, idx, w, wstrides, nout, nrows, blk_e, P, epi=0, gate=None, aux=None, ws=None):
    """→ (P, nout) [, второй выход]: строка p = a[idx[p]] (или a[p]) @ W_e^T; W[e, n, k] по шагам wstrides.
    ws (E, nout) fp32 — шкалы int8-весов w (только прямой проход)."""
    qw = ws is not None
    assert (w.dtype == torch.int8 and epi != 2 and ws.is_contiguous()) if qw else a.dtype == w.dtype, (a.dtype, w.dtype)
    K = a.size(1)
    out = torch.empty(P, nout, device=a.device, dtype=a.dtype)
    gather = idx is not None
    nt = triton.cdiv(nout, 64)  # частичные суммы dgate: место под самый мелкий BN (лишние столбцы — нули)
    out2 = (torch.empty(P, nout, device=a.device, dtype=a.dtype) if epi == 1 else
            torch.zeros(P, nt, device=a.device, dtype=torch.float32) if epi == 2 else out)
    grid = lambda m: (P // m["BMc"], triton.cdiv(nout, m["BN"]))  # noqa: E731
    _ggemm[grid](a, idx if gather else blk_e, w, out, out2, aux if aux is not None else out,
                 gate if gate is not None else out, blk_e, nrows, nout, K, a.stride(0), *wstrides, out.stride(0),
                 out2.stride(0), ws if qw else out, GATHER=gather, EPI=epi, WKMAJ=wstrides[2] == 1, QW=qw, LB=BM)
    return (out, out2) if epi else out


def wgrad(lm, lidx, rm, ridx, estart, eend, E):
    """→ (E, M, N): Σ по строкам эксперта lm[lsrc]^T · rm[rsrc]."""
    M, N = lm.size(1), rm.size(1)
    out = torch.empty(E, M, N, device=lm.device, dtype=lm.dtype)
    grid = lambda m: (E, triton.cdiv(M, m["BMW"]), triton.cdiv(N, m["BNW"]))  # noqa: E731
    _wgrad[grid](lm, lidx if lidx is not None else estart, rm, ridx if ridx is not None else estart, out, estart, eend,
                 M, N, lm.stride(0), rm.stride(0), out.stride(0), out.stride(1), LG=lidx is not None, RG=ridx is not None)
    return out


def gsum(y, pos, N, dtype):
    """→ (N, d): сумма k строк раскладки каждого токена в FP32 (как MoE._combine)."""
    D = y.size(1)
    out = torch.empty(N, D, device=y.device, dtype=dtype)
    _gsum[(N, triton.cdiv(D, 256))](y, pos, out, D, KP=pos.numel() // N, BD=256, num_warps=2)
    return out


@torch.library.custom_op("nanogpt::moe_ffn", mutates_args=())
def moe_ffn(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, tok: torch.Tensor, gate: torch.Tensor,
            blk_e: torch.Tensor, nrows: torch.Tensor, pos: torch.Tensor, estart: torch.Tensor, eend: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x (N,d) bf16; w1 (E,h,d) bf16 (fc); w2 (E,d,h) bf16 (proj, вид с шагами); tok (P,) int32 — токен строки
    раскладки (−1 пусто); gate (P,) fp32 — вес строки; blk_e (P/BM,) int32 — эксперт блока; nrows (1,) int32 —
    конец раскладки; pos (N·k,) int64 — строка раскладки пары (токен, j); estart/eend (E,) int32 — границы
    строк эксперта (нужны обратному проходу). → out (N,d) fp32, hpre, hg (для обратного)."""
    P, N = tok.numel(), x.size(0)
    E, h, d = w1.shape
    with torch.autocast("cuda", enabled=False):
        # активация и вес — в FP32 (как под autocast в пути bmm), в bf16 — только вход второго GEMM
        hpre, hg = ggemm(x, tok, w1, (w1.stride(0), w1.stride(1), w1.stride(2)), h, nrows, blk_e, P, epi=1, gate=gate)
        y = ggemm(hg, None, w2, (w2.stride(0), w2.stride(1), w2.stride(2)), d, nrows, blk_e, P)
        return gsum(y, pos, N, torch.float32), hpre, hg


@moe_ffn.register_fake
def _(x, w1, w2, tok, gate, blk_e, nrows, pos, estart, eend):
    P, h = tok.numel(), w1.size(1)
    return (x.new_empty(x.shape, dtype=torch.float32), x.new_empty(P, h), x.new_empty(P, h))


@torch.library.custom_op("nanogpt::moe_ffn_bwd", mutates_args=())
def moe_ffn_bwd(dout: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, tok: torch.Tensor,
                gate: torch.Tensor, blk_e: torch.Tensor, nrows: torch.Tensor, pos: torch.Tensor, estart: torch.Tensor,
                eend: torch.Tensor, hpre: torch.Tensor, hg: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    P, N = tok.numel(), x.size(0)
    E, h, d = w1.shape
    with torch.autocast("cuda", enabled=False):
        db = dout.to(x.dtype).contiguous()
        # dHg[p] = dout[tok p] · W2_e  (W2_e: d × h; выход по h, свёртка по d)
        dhpre, dgp = ggemm(db, tok, w2, (w2.stride(0), w2.stride(2), w2.stride(1)), h, nrows, blk_e, P, epi=2,
                           gate=gate, aux=hpre)
        dgate = dgp.sum(1)
        dw2 = wgrad(db, tok, hg, None, estart, eend, E)        # (E, d, h)
        dw1 = wgrad(dhpre, None, x, tok, estart, eend, E)      # (E, h, d)
        dxp = ggemm(dhpre, None, w1, (w1.stride(0), w1.stride(2), w1.stride(1)), d, nrows, blk_e, P)
        return gsum(dxp, pos, N, x.dtype), dw1, dw2, dgate


@moe_ffn_bwd.register_fake
def _(dout, x, w1, w2, tok, gate, blk_e, nrows, pos, estart, eend, hpre, hg):
    E, h, d = w1.shape
    return (torch.empty_like(x), w1.new_empty(E, h, d), w1.new_empty(E, d, h), gate.new_empty(gate.shape))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs, output[1], output[2])


def _backward(ctx, dout, _dh, _dg):
    x, w1, w2, tok, gate, blk_e, nrows, pos, estart, eend, hpre, hg = ctx.saved_tensors
    dx, dw1, dw2, dgate = torch.ops.nanogpt.moe_ffn_bwd(dout, x, w1, w2, tok, gate, blk_e, nrows, pos, estart, eend,
                                                         hpre, hg)
    return dx, dw1, dw2, None, dgate, None, None, None, None, None


moe_ffn.register_autograd(_backward, setup_context=_setup)


def route(eid, gate, N, k, E):
    """Раскладка пар по экспертам (всё на устройстве, без синхронизации; формы постоянны).
    eid, gate (N·k,) в порядке (токен, j). → tok, gate_p, blk_e, nrows, pos, estart, eend, counts."""
    dev = eid.device
    R = N * k
    P = (R // BM + E) * BM
    order = eid.argsort(stable=True)
    # счёт в FP32 и обратно в целые: для int64 torch.compile не умеет атомарное сложение и уходит в index_put
    # с сортировкой всех N·k индексов (~1.2 мс на слой, ~15 % шага на H100); сумма единиц в FP32 точна до 2^24
    counts = torch.zeros(E, dtype=torch.float32, device=dev).index_add_(
        0, eid, torch.ones(eid.shape, dtype=torch.float32, device=dev)).long()
    padc = (counts + BM - 1) // BM * BM
    eend = padc.cumsum(0)
    estart = eend - padc
    eid_s = eid[order]
    dest = estart[eid_s] + torch.arange(R, device=dev) - (counts.cumsum(0) - counts)[eid_s]
    pos = torch.empty_like(dest)
    pos[order] = dest  # строка раскладки пары (токен, j) в исходном порядке
    ar = torch.arange(R, device=dev)
    tok = torch.full((P,), -1, dtype=torch.int32, device=dev).index_put((pos,), (ar // k).to(torch.int32))
    # вес по pos (перестановка без повторов): обратный проход — простой сбор, без сортировки index_put
    gate_p = gate.new_zeros(P, dtype=torch.float32).index_put((pos,), gate.float())
    blk_e = torch.bucketize(torch.arange(P // BM, device=dev) * BM, eend, right=True).clamp_(max=E - 1).to(torch.int32)
    return tok, gate_p, blk_e, eend[-1:].to(torch.int32), pos, estart.to(torch.int32), eend.to(torch.int32), counts


def moe_experts(x, w1, w2, eid, gate, k):
    """Выход экспертов (N,d) fp32: x (N,d), w1 = fc (E·h × d) как (E,h,d), w2 = proj (d × E·h) как (d,E,h)."""
    N = x.size(0)
    E = w1.size(0)
    tok, gate_p, blk_e, nrows, pos, estart, eend, counts = route(eid, gate, N, k, E)
    out, _, _ = moe_ffn(x, w1, w2.permute(1, 0, 2), tok, gate_p, blk_e, nrows, pos, estart, eend)
    return out, counts


def moe_experts_q8(x, q1, s1, q2, s2, eid, gate, k):
    """Как moe_experts, но веса экспертов в int8 (только генерация, без autograd): q1 (E,h,d), s1 (E,h) — fc;
    q2 (E,d,h), s2 (E,d) — proj; шкалы fp32 на выходной канал. x (N,d) bf16 → (N,d) fp32, counts."""
    N = x.size(0)
    E, h, d = q1.shape
    tok, gate_p, blk_e, nrows, pos, _, _, counts = route(eid, gate, N, k, E)
    P = tok.numel()
    _, hg = ggemm(x, tok, q1, q1.stride(), h, nrows, blk_e, P, epi=1, gate=gate_p, ws=s1)
    y = ggemm(hg, None, q2, q2.stride(), d, nrows, blk_e, P, ws=s2)
    return gsum(y, pos, N, torch.float32), counts
