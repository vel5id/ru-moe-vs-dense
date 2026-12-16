"""FP8 для проекций внимания (Attn.q, k, v, proj): e4m3 вперёд, e5m2 для градиента выхода.

Масштаб динамический: amax по тензору (tensorwise) или по строкам (rowwise, только прямой проход)
считается на устройстве — синхронизаций с хостом нет. Накопление в fp32 внутри torch._scaled_mm.
- convert_fp8(model) вызывать до torch.compile; wte/head, роутер, conf и эксперты не трогаются.
- FP8 только при обучении (training и включён градиент); eval и генерация идут обычным F.linear.
- Модуль остаётся nn.Linear (меняется только класс): те же параметры, имена и state_dict.
- На CPU _scaled_mm заменён эмуляцией в fp32 (для тестов); supported() на CPU — False.
"""
import torch
import torch.nn as nn

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
FMAX = {E4M3: 448.0, E5M2: 57344.0}
EPS = 1e-12  # нижняя граница amax: нулевой тензор даёт конечный масштаб и нули
ATTN = ("q", "k", "v", "proj")


def amax_scale(x, dtype, dim=None):
    """Множитель s = max_fp8 / amax (fp32, на устройстве); dim=None — один на тензор, иначе по оси dim (keepdim)."""
    a = x.detach().abs()
    a = a.amax() if dim is None else a.amax(dim=dim, keepdim=True)
    return FMAX[dtype] / a.float().clamp(min=EPS)


def quantize(x, dtype, dim=None):
    """x → (x8, inv), x ≈ x8.float() · inv. clamp — от выхода за ±max при округлении масштаба."""
    s = amax_scale(x, dtype, dim)
    x8 = (x.float() * s).clamp(-FMAX[dtype], FMAX[dtype]).to(dtype)
    return x8, s.reciprocal()


def mm8(a8, b8, sa, sb, out_dtype):
    """a8 [M,K] (по строкам) · b8 [K,N] (по столбцам) с обратными масштабами sa, sb → out_dtype.
    tensorwise: sa, sb — скаляры; rowwise: sa [M,1], sb [1,N]. На CPU — эмуляция в fp32."""
    if a8.is_cuda:
        return torch._scaled_mm(a8, b8, scale_a=sa, scale_b=sb, out_dtype=out_dtype)
    return ((a8.float() * sa) @ (b8.float() * sb)).to(out_dtype)


def col_major(t):
    """Та же матрица, но в памяти по столбцам (так _scaled_mm требует второй множитель)."""
    return t.t().contiguous().t()


class _FP8Linear(torch.autograd.Function):
    """y = x·wᵀ в FP8. Назад: dX = g·w и dW = gᵀ·x (g в e5m2, всё tensorwise); dw_fp8=False — dW в bf16."""

    @staticmethod
    def forward(ctx, x, w, rowwise, dw_fp8, out_dtype):
        x2 = x.reshape(-1, x.shape[-1])
        if rowwise:
            x8, sx = quantize(x2, E4M3, -1)                 # [M,1]
            w8, sw = quantize(w, E4M3, -1)                  # [N,1] → для b нужен [1,N]
            y = mm8(x8, w8.t(), sx, sw.t(), out_dtype)
            # масштабы по строкам не годятся для обратного прохода (свёртка по другой оси) — пересчёт там
            ctx.save_for_backward(x2, w)
        else:
            x8, sx = quantize(x2, E4M3)
            w8, sw = quantize(w, E4M3)
            y = mm8(x8, w8.t(), sx, sw, out_dtype)
            # x в fp8 вдвое меньше bf16; для dW в bf16 нужен исходный x
            if dw_fp8:
                ctx.save_for_backward(x8, sx, w8, sw)
            else:
                ctx.save_for_backward(x8, sx, w8, sw, x2)
        ctx.rowwise, ctx.dw_fp8, ctx.x_dtype, ctx.x_shape = rowwise, dw_fp8, x.dtype, x.shape
        return y.view(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, gy):
        if ctx.rowwise:
            x2, w = ctx.saved_tensors
            x8, sx = quantize(x2, E4M3)
            w8, sw = quantize(w, E4M3)
        elif ctx.dw_fp8:
            x8, sx, w8, sw = ctx.saved_tensors
            x2 = None
        else:
            x8, sx, w8, sw, x2 = ctx.saved_tensors
        g2 = gy.reshape(-1, gy.shape[-1])
        g8, sg = quantize(g2, E5M2)
        dx = mm8(g8, col_major(w8), sg, sw, ctx.x_dtype)                   # [M,N]·[N,K]
        if ctx.dw_fp8:
            dw = mm8(g8.t().contiguous(), col_major(x8), sg, sx, torch.float32)  # [N,M]·[M,K]
        else:
            if x2 is None:
                x2 = x8.float() * sx
            dw = (g2.t().to(torch.bfloat16) @ x2.to(torch.bfloat16)).float()
        return dx.view(ctx.x_shape), dw, None, None, None


class FP8Linear(nn.Linear):
    """nn.Linear без bias, у которого обучающий прямой проход идёт через FP8 (см. _FP8Linear)."""
    fp8_rowwise = False
    fp8_dw = True

    def forward(self, x):
        M = x.numel() // x.shape[-1]
        if not (self.training and torch.is_grad_enabled()) or M % 16:
            return super().forward(x)  # eval, генерация, неудобные размеры — как было
        dev = x.device.type
        dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype
        return _FP8Linear.apply(x, self.weight, self.fp8_rowwise, self.fp8_dw, dt)


_SUPPORTED = {}


def supported(rowwise=False):
    """(bool, причина): есть ли CUDA и работает ли _scaled_mm для нужных сочетаний типов. Результат кэшируется."""
    if rowwise in _SUPPORTED:
        return _SUPPORTED[rowwise]
    if not torch.cuda.is_available():
        return False, "нет CUDA"
    try:
        g = torch.Generator(device="cuda").manual_seed(0)
        a = torch.randn(32, 64, device="cuda", generator=g)
        b = torch.randn(48, 64, device="cuda", generator=g)
        dim = -1 if rowwise else None
        a8, sa = quantize(a, E4M3, dim)
        b8, sb = quantize(b, E4M3, dim)
        y = mm8(a8, b8.t(), sa, sb.t() if rowwise else sb, torch.bfloat16)        # прямой проход
        g8, sg = quantize(torch.randn(32, 48, device="cuda", generator=g), E5M2)
        b8t, sbt = quantize(b, E4M3)
        a8t, sat = quantize(a, E4M3)
        mm8(g8, col_major(b8t), sg, sbt, torch.bfloat16)                          # dX: e5m2 · e4m3
        mm8(g8.t().contiguous(), col_major(a8t), sg, sat, torch.float32)          # dW: e5m2 · e4m3 → fp32
        ref = a @ b.t()
        rel = ((y.float() - ref).norm() / ref.norm()).item()
        res = (True, f"ok rel={rel:.4f}") if rel < 0.1 else (False, f"неверный результат rel={rel:.4f}")
    except Exception as e:  # noqa: BLE001 — любая ошибка ядра означает «не поддерживается»
        res = (False, f"{type(e).__name__}: {e}"[:300])
    _SUPPORTED[rowwise] = res
    return res


def convert_fp8(model, scope="attn", rowwise=False, dw_fp8=True):
    """Attn.{q,k,v,proj} → FP8Linear (на месте, до torch.compile). → {"converted": [...], "skipped": [...]}.
    Модель на CUDA без поддержки _scaled_mm — ошибка (иначе замер «fp8» молча оказался бы bf16)."""
    if scope != "attn":
        raise ValueError(f"scope={scope!r}: поддерживается только 'attn'")
    from model_arch import Attn
    p = next(model.parameters())
    if p.is_cuda:
        ok, why = supported(rowwise)
        if not ok:
            raise RuntimeError(f"FP8 не поддерживается: {why}")
    conv, skip = [], []
    for name, mod in model.named_modules():
        if not isinstance(mod, Attn):
            continue
        for a in ATTN:
            lin, full = getattr(mod, a), f"{name}.{a}"
            if type(lin) is FP8Linear:
                skip.append(f"{full}: уже FP8")
            elif type(lin) is not nn.Linear or lin.bias is not None:
                skip.append(f"{full}: не nn.Linear без bias")
            elif lin.in_features % 16 or lin.out_features % 16:
                skip.append(f"{full}: размеры не кратны 16")
            else:
                lin.__class__ = FP8Linear  # смена класса: параметры и state_dict прежние
                lin.fp8_rowwise, lin.fp8_dw = bool(rowwise), bool(dw_fp8)
                conv.append(full)
    return {"converted": conv, "skipped": skip, "rowwise": bool(rowwise), "dw_fp8": bool(dw_fp8)}
