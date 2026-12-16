"""
GPT с переключаемыми «современными» деталями — для честного сравнения архитектур.

modern=False  → наш GPT-2 (как model.py с bias=False): обучаемые позиции (wpe), LayerNorm, GELU.
modern=True   → набор как в karpathy/nanochat (gpt.py): RoPE вместо wpe, RMSNorm без параметров,
                QK-norm, ReLU² в MLP, norm после эмбеддинга, GQA (n_kv_head < n_head).
Всё прочее (bias=False, связанные эмбеддинги, инициализация) одинаково у обоих вариантов,
чтобы разница была только в перечисленном.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:  # ядра MoE на Triton (moe_impl="triton"); без triton/CUDA — прежние пути
    import moe_triton
except Exception:  # noqa: BLE001
    moe_triton = None


@dataclass
class ArchConfig:
    vocab_size: int = 32768
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    n_kv_head: int = 8
    n_embd: int = 512
    modern: bool = False
    rope_base: float = 10000.0
    n_expert: int = 0        # >0 → вместо MLP в каждом слое MoE из n_expert экспертов
    top_k: int = 0           # сколько экспертов работает на одном токене
    expert_hidden: int = 0   # ширина скрытого слоя одного эксперта (4·n_embd / гранулярность)
    aux_coef: float = 0.01   # вес штрафа за неравномерную загрузку экспертов
    aux_global: bool = False  # True → доли загрузки f в штрафе берутся по всему прошлому шагу (все микробатчи),
                              # а не по текущему микробатчу (Qiu et al. 2025, arXiv 2501.11873, global-batch LBL)
    z_coef: float = 0.0      # router z-loss (ST-MoE): штраф за рост логитов роутера, не даёт им насыщаться
    bias_balance: float = 0.0  # >0 → балансировка без штрафа (DeepSeek-V3): поправка к логитам при выборе экспертов,
                               # после каждого шага сдвигается на ±bias_balance к равной загрузке
    bias_quantile: float = 0.0  # >0 → поправка по прямому измерению: за шаг эксперт сдвигается на эту долю расстояния
                                # (в единицах логита) до своей равной доли токенов; работает вне коридора bias_band
    bias_band: float = 2.0   # коридор загрузки [1/band, band] от равной, внутри которого поправка не меняется
    gate_floor: float = 0.0  # минимальный вес выбранного эксперта (в долях от среднего 1), чтобы он получал градиент
    bias_center: bool = False  # True → после шага балансировки поправка ebias центрируется (среднее 0 по слою). На выбор
                               # top-k не влияет (сдвиг всех логитов), убирает дрейф: у MoE-64 среднее ebias доходило до ~90
    moe_chunk: int = 1024    # размер куска при раскладке токенов по экспертам (на результат не влияет)
    moe_cap: float = 0.0     # >0 → раскладка с фиксированной вместимостью: у эксперта moe_cap × (равная доля) мест,
                             # лишние назначения отбрасываются; один bmm без дополнения и без копирования весов
    conf_head: bool = False  # голова уверенности: вероятность, что предсказанный токен верен
    ce_chunk: int = 1024     # >0 → без torch.compile потеря считается кусками по столько позиций, полные логиты
                             # (B·T × словарь) не хранятся: Dense-110M, батч 12 — 13.1 → 9.2 ГБ (замер 2026-12-13).
                             # Под torch.compile не используется: компилятор сам сливает потерю, кусками было
                             # не меньше памяти и до 13 % медленнее. На результат не влияет (до округления)


def rms(x):
    return F.rms_norm(x, (x.size(-1),))


def rope_cache(T, hd, base, device):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos()[None, None], f.sin()[None, None]  # (1,1,T,hd/2)


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.hd = c, c.n_embd // c.n_head
        kv = c.n_kv_head if c.modern else c.n_head
        self.kv = kv
        self.q = nn.Linear(c.n_embd, c.n_head * self.hd, bias=False)
        self.k = nn.Linear(c.n_embd, kv * self.hd, bias=False)
        self.v = nn.Linear(c.n_embd, kv * self.hd, bias=False)
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=False)

    def forward(self, x, cs, cache=None):
        """cache — (KVCache, номер слоя): ключи и значения прошлых позиций берутся из кэша, новые дописываются."""
        B, T, _ = x.shape
        q = self.q(x).view(B, T, -1, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, -1, self.hd).transpose(1, 2)
        v = self.v(x).view(B, T, -1, self.hd).transpose(1, 2)
        if self.c.modern:
            q, k = apply_rope(q, *cs), apply_rope(k, *cs)
            q, k = rms(q), rms(k)
        mask, causal = None, True
        if cache is not None:
            kv, layer = cache
            k, v, mask, causal = kv.attend(layer, k, v)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=self.kv != self.c.n_head)
        return self.proj(y.transpose(1, 2).reshape(B, T, -1))


class KVCache:
    """Ключи и значения внимания всех слоёв для генерации: каждый новый токен считается один раз.
    Буферы на max_len позиций выделяются при первой записи (в том dtype, что дают слои).
    pos — сколько позиций уже в кэше. Режим graph (для GraphDecoder): позиция берётся из тензора pos_t, внимание
    идёт по всему буферу с маской — формы постоянны и шаг можно записать в CUDA graph."""

    def __init__(self, n_layer, max_len):
        self.k, self.v = [None] * n_layer, [None] * n_layer
        self.max_len, self.pos = max_len, 0
        self.graph, self.pos_t, self.ar = False, None, None

    def attend(self, layer, k, v):
        """Дописать новые k, v (B,h,T,hd) → ключи и значения для внимания, маска, is_causal."""
        T, p = k.size(2), self.pos
        if self.k[layer] is None:
            shape = (*k.shape[:2], self.max_len, k.size(3))
            # нули, а не empty: в режиме graph замаскированные места умножаются на вес 0, NaN там недопустим.
            # Ключи — в dtype значений: под autocast k после RoPE/QK-norm в FP32, а SDPA всё равно приводит его
            # к bf16 — буфер FP32 переводился бы в bf16 целиком на каждом шаге (результат тот же, а время ~25 %)
            self.k[layer], self.v[layer] = k.new_zeros(shape, dtype=v.dtype), v.new_zeros(shape)
        kb, vb = self.k[layer], self.v[layer]
        if self.graph:
            kb.index_copy_(2, self.pos_t, k.to(kb.dtype))
            vb.index_copy_(2, self.pos_t, v)
            return kb, vb, self.ar <= self.pos_t, False
        kb[:, :, p:p + T] = k.to(kb.dtype)
        vb[:, :, p:p + T] = v
        mask = None
        if p > 0 and T > 1:  # новые запросы видят весь кэш и причинно — друг друга
            mask = torch.ones(T, p + T, dtype=torch.bool, device=k.device).tril(p)
        return kb[:, :, :p + T], vb[:, :, :p + T], mask, p == 0

    def rope(self, cos, sin, T):
        if self.graph:
            return cos.index_select(2, self.pos_t), sin.index_select(2, self.pos_t)
        return cos[:, :, self.pos:self.pos + T], sin[:, :, self.pos:self.pos + T]

    def positions(self, T, device):
        return self.pos_t if self.graph else torch.arange(self.pos, self.pos + T, device=device)


class GraphDecoder:
    """Генерация по одному токену с KV-кэшем, шаг записан в CUDA graph. Без него шаг упирается не в расчёт,
    а в запуск ~1300 мелких ядер (замер 2026-12-13: GPU занят 7 мс из 47 мс на токен у MoE-110M).
    prefill(ids) → логиты после промпта; decode(tok) → логиты после ещё одного токена."""

    def __init__(self, g, max_len=None):
        self.g, self.dev = g, next(g.parameters()).device
        c = self.cache = KVCache(g.c.n_layer, max_len or g.c.block_size)
        c.pos_t = torch.zeros(1, dtype=torch.long, device=self.dev)
        c.ar = torch.arange(c.max_len, device=self.dev)
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=self.dev)
        self.graph = self.out = None
        self.amp = True  # False → расчёт в fp32 (для проверок); менять только до первого prefill

    def _step(self, idx):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            return self.g.step(idx, self.cache)

    def prefill(self, ids):
        c = self.cache
        c.graph, c.pos = False, 0
        lg = self._step(torch.tensor(ids, device=self.dev)[None])
        if self.graph is None:
            self._capture()
        return lg[0].float()

    def _capture(self):
        c, p = self.cache, self.cache.pos
        c.graph = True
        c.pos_t.fill_(p)  # прогрев пишет в место p — настоящий шаг перезапишет его до чтения
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step(self.tok)
                c.pos = p
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._step(self.tok)
        c.pos, c.graph = p, False

    def decode(self, tok):
        c = self.cache
        self.tok.fill_(tok)
        c.pos_t.fill_(c.pos)
        self.graph.replay()
        c.pos += 1
        return self.out[0].float().clone()  # копия: self.out перезапишется следующим шагом


def inference_bf16(g):
    """Только для генерации на GPU: веса линейных слоёв переводятся в bf16 один раз. Под autocast они и так
    приводятся к bf16 при каждом вызове (у MoE — все эксперты слоя через w.to(dt)): ~2.7 ГБ лишнего трафика
    памяти на шаг при любом B. Округление то же, поэтому и результат тот же. Эмбеддинг остаётся fp32
    (остаточный поток в fp32, как раньше), голова отвязывается от него своей bf16-копией. Повторный вызов
    ничего не делает. После этого модель не для обучения."""
    if getattr(g, "_inf_bf16", False):
        return g
    for mod in g.modules():
        if isinstance(mod, nn.Linear) and mod is not g.head:
            mod.weight.data = mod.weight.data.to(torch.bfloat16)
    g.head.weight = nn.Parameter(g.wte.weight.detach().to(torch.bfloat16), requires_grad=False)
    g._inf_bf16 = True
    return g


class BatchKVCache:
    """KV-кэш BatchDecoder: B строк с промптами разной длины.
    Префилл — все промпты разом, дополненные справа до общей длины (позиция начинается с 0). Причинная маска
    не даёт настоящим токенам видеть хвост, а ключи хвоста затираются шагами генерации.
    Шаг генерации (graph=True): позиция строки b — pos_t[b] (длина промпта + число сгенерированных токенов);
    запись по (b, pos_t[b]); внимание идёт по всему буферу с маской ar <= pos_t[b]. Формы постоянны, поэтому
    шаг записывается в CUDA graph."""

    def __init__(self, n_layer, max_len, B, device):
        self.k, self.v = [None] * n_layer, [None] * n_layer
        self.max_len, self.pos, self.graph = max_len, 0, False
        self.pos_t = torch.zeros(B, dtype=torch.long, device=device)
        self.ar = torch.arange(max_len, device=device)
        self.rows = torch.arange(B, device=device)

    def attend(self, layer, k, v):
        if self.k[layer] is None:
            shape = (*k.shape[:2], self.max_len, k.size(3))
            self.k[layer], self.v[layer] = k.new_zeros(shape, dtype=v.dtype), v.new_zeros(shape)  # см. KVCache
        kb, vb = self.k[layer], self.v[layer]
        if self.graph:  # k, v: (B, h, 1, hd)
            kb[self.rows, :, self.pos_t] = k[:, :, 0].to(kb.dtype)
            vb[self.rows, :, self.pos_t] = v[:, :, 0]
            return kb, vb, (self.ar[None, :] <= self.pos_t[:, None])[:, None, None, :], False
        T = k.size(2)  # префилл: всегда с позиции 0
        kb[:, :, :T] = k.to(kb.dtype)
        vb[:, :, :T] = v
        return kb[:, :, :T], vb[:, :, :T], None, True

    def rope(self, cos, sin, T):
        if self.graph:
            return cos[0, 0].index_select(0, self.pos_t)[:, None, None], sin[0, 0].index_select(0, self.pos_t)[:, None, None]
        return cos[:, :, :T], sin[:, :, :T]

    def positions(self, T, device):
        return self.pos_t[:, None] if self.graph else torch.arange(T, device=device)


class BatchDecoder:
    """Генерация B последовательностей сразу: префилл всех промптов одним проходом, затем шаг на B токенов,
    записанный в CUDA graph (как GraphDecoder, но веса читаются один раз на B строк).
    prefill(prompts) — ровно B списков id → логиты (B,V) после каждого промпта; decode(tok (B,)) → логиты (B,V).
    Граф записывается один раз и переиспользуется для следующих батчей того же размера."""

    def __init__(self, g, B, max_len=None):
        self.g, self.B = g, B
        self.dev = next(g.parameters()).device
        self.cache = BatchKVCache(g.c.n_layer, max_len or g.c.block_size, B, self.dev)
        self.tok = torch.zeros(B, 1, dtype=torch.long, device=self.dev)
        self.graph = self.out = None
        self.use_graph = self.amp = self.dev.type == "cuda"  # на CPU (тесты) — тот же шаг без графа, в fp32

    def _step(self, idx):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            x, _, _ = self.g.trunk(idx, self.cache)
            return self.g.head(x[:, -1])

    def prefill(self, prompts):
        if len(prompts) != self.B:
            raise ValueError(f"нужно {self.B} промптов, а не {len(prompts)}")
        c = self.cache
        lens = torch.tensor([len(p) for p in prompts], device=self.dev)
        T = int(max(len(p) for p in prompts))
        if T >= c.max_len:
            raise ValueError(f"промпт длиной {T} не оставляет места в контексте {c.max_len}")
        idx = torch.zeros(self.B, T, dtype=torch.long, device=self.dev)
        for b, p in enumerate(prompts):
            idx[b, :len(p)] = torch.tensor(p, device=self.dev)
        c.graph, c.pos = False, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            x, _, _ = self.g.trunk(idx, c)
            lg = self.g.head(x[c.rows, lens - 1])
        c.pos_t.copy_(lens)
        if self.use_graph and self.graph is None:
            self._capture()
        return lg.float()

    def _capture(self):
        c = self.cache
        c.graph = True  # прогрев и запись пишут в места pos_t — настоящий шаг перезапишет их до чтения
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step(self.tok)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._step(self.tok)

    def decode(self, tok):
        self.tok.copy_(tok.view(-1, 1))
        if self.use_graph:
            self.graph.replay()
        else:
            self.cache.graph = True
            self.out = self._step(self.tok)
        self.cache.pos_t.add_(1).clamp_(max=self.cache.max_len - 1)  # за край не пишем; такие строки снимает generate_batch
        return self.out.float()


class _ChunkedCE(torch.autograd.Function):
    """Кросс-энтропия головы x @ wᵀ кусками по chunk позиций; градиенты по x и w считаются сразу в прямом
    проходе (как в Liger Kernel), поэтому логиты всего батча (B·T × V) ни в какой момент не лежат в памяти."""

    @staticmethod
    def forward(ctx, x, w, y, chunk, need_grad):
        n = (y != -1).sum().clamp(min=1)
        tot = x.new_zeros((), dtype=torch.float32)
        pred = torch.empty_like(y)
        dx = torch.empty_like(x) if need_grad else None
        dw = torch.zeros(w.shape, dtype=torch.float32, device=w.device) if need_grad else None
        for i in range(0, x.size(0), chunk):
            xc, yc = x[i:i + chunk], y[i:i + chunk]
            lg = (xc @ w.t()).float()
            lse = lg.logsumexp(-1)
            ok = yc != -1
            yi = yc.clamp(min=0)
            tot = tot + ((lse - lg.gather(1, yi[:, None]).squeeze(1)) * ok).sum()
            pred[i:i + chunk] = lg.argmax(-1)
            if need_grad:
                g = (lg - lse[:, None]).exp_()  # softmax
                g.scatter_add_(1, yi[:, None], -torch.ones_like(g[:, :1]))
                g = (g * ok[:, None]).to(x.dtype)
                dx[i:i + chunk] = g @ w
                dw.add_(g.t() @ xc)
        if need_grad:
            ctx.save_for_backward(dx / n.to(dx.dtype), (dw / n).to(w.dtype))
        ctx.mark_non_differentiable(pred)
        return tot / n, pred

    @staticmethod
    def backward(ctx, g_loss, g_pred):
        dx, dw = ctx.saved_tensors
        return dx * g_loss.to(dx.dtype), dw * g_loss.to(dw.dtype), None, None, None


def chunked_ce(x, w, targets, chunk):
    """→ (средняя кросс-энтропия по позициям с целью != -1, argmax логитов (B,T))."""
    if torch.is_autocast_enabled():
        dt = torch.get_autocast_dtype("cuda")
        x, w = x.to(dt), w.to(dt)
    B, T, d = x.shape
    loss, pred = _ChunkedCE.apply(x.reshape(B * T, d), w, targets.reshape(-1), chunk, torch.is_grad_enabled())
    return loss, pred.view(B, T)


def _gmm_ref(a, b, offs):
    """Эталон grouped_mm чистым torch: a (M,K), b (G,K,N), offs (G,) — концы групп строк a (по возрастанию);
    строки группы g умножаются на b[g], строки после offs[-1] дают нули. Цикл по группам с .tolist() —
    синхронизация с хостом: только для CPU-тестов и как запасной путь вне CUDA/bf16."""
    outs, s = [], 0
    for g, e in enumerate(offs.tolist()):
        outs.append(a[s:e] @ b[g])
        s = e
    if s < a.size(0):
        outs.append(a.new_zeros(a.size(0) - s, b.size(2)))
    return torch.cat(outs)


class _GMM(torch.autograd.Function):
    """F.grouped_mm с явным обратным проходом: оба прохода в bf16 при выключенном autocast, градиент выхода
    приводится к bf16 и делается плотным. Прямой вызов F.grouped_mm в слое MoE под autocast падал на sm_120
    (a1_probe_gmm 2026-12-13: "expected mat1 and mat2 to have the same dtype, float != BFloat16"; в каком
    проходе — не выяснено), встроенный обратный проход на CPU падает при градиенте с нулевыми шагами.
    Строки после offs[-1] не используются (у нас offs[-1] = M всегда)."""

    @staticmethod
    def forward(ctx, a, b, offs):
        with torch.autocast(a.device.type, enabled=False):
            a, b = a.to(torch.bfloat16).contiguous(), b.to(torch.bfloat16)
            ctx.save_for_backward(a, b, offs)
            return F.grouped_mm(a, b, offs=offs)

    @staticmethod
    def backward(ctx, g):
        a, b, offs = ctx.saved_tensors
        da = db = None
        with torch.autocast(a.device.type, enabled=False):
            g = g.to(torch.bfloat16).contiguous()
            if ctx.needs_input_grad[0]:
                da = F.grouped_mm(g, b.transpose(-2, -1), offs=offs)  # (M,N)·(N,K) по группам
            if ctx.needs_input_grad[1]:
                db = F.grouped_mm(a.t(), g, offs=offs)  # (K,M)·(M,N), M режется по offs → (G,K,N)
        return da, db, None


def gmm(a, b, offs):
    """Групповое умножение для MoE без потерь: на CUDA в bf16 — grouped_mm (offs int32 на устройстве, без
    дополнения групп), иначе — _gmm_ref."""
    if a.is_cuda and a.dtype == torch.bfloat16:
        return _GMM.apply(a, b, offs)
    return _gmm_ref(a, b, offs)


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.modern = c.modern
        self.fc = nn.Linear(c.n_embd, 4 * c.n_embd, bias=False)
        self.proj = nn.Linear(4 * c.n_embd, c.n_embd, bias=False)

    def forward(self, x):
        h = self.fc(x)
        h = F.relu(h).square() if self.modern else F.gelu(h)
        return self.proj(h)


class MoE(nn.Module):
    """n_expert экспертов (MLP со скрытым слоем expert_hidden); на каждый токен работают top_k лучших по роутеру.

    Веса всех экспертов лежат в двух обычных матрицах (fc: E·h × d, proj: d × E·h), чтобы их принимал Muon.
    Считаются только выбранные пары (токен, эксперт). Пары сортируются по эксперту и режутся на куски по S строк;
    очередь каждого эксперта дополняется пустыми строками до целого числа кусков, поэтому в куске всегда один
    эксперт. Число кусков фиксировано (N·k/S + E), так что объём расчёта не зависит от того, насколько неравномерно
    роутер загрузил экспертов, и формы тензоров постоянны (torch.compile не пересобирает граф).

    Настройки времени выполнения (не в cfg и не в state_dict; задаются через GPTArch.set_runtime):
    impl = "grouped" — путь без потерь (cap 0 или оценка) через grouped_mm вместо кусков bmm;
    stable — устойчивая сортировка в forward_cap (слой под checkpoint: пересчёт обязан дать ту же раскладку).
    """
    impl = "bmm"
    stable = False
    q8 = None  # (q1, s1, q2, s2) — int8-веса экспертов для генерации (quant.pack_experts_q8), путь triton

    def __init__(self, c):
        super().__init__()
        self.E, self.k, self.h, self.d = c.n_expert, c.top_k, c.expert_hidden, c.n_embd
        self.modern, self.chunk, self.cap = c.modern, c.moe_chunk, c.moe_cap
        self.z_on = c.z_coef > 0
        self.floor, self.qmode = c.gate_floor, c.bias_quantile > 0
        if c.bias_balance > 0 or self.qmode:
            # поправка влияет только на выбор top_k, не на веса выбранных экспертов; обновляется в цикле обучения
            self.register_buffer("ebias", torch.zeros(self.E))
        else:
            self.ebias = None
        if c.aux_global:  # доли загрузки за прошлый шаг; обновляет GPTArch.update_expert_bias
            self.register_buffer("gfreq", torch.full((self.E,), 1.0 / self.E))
        else:
            self.gfreq = None
        self.router = nn.Linear(self.d, self.E, bias=False)
        self.fc = nn.Linear(self.d, self.E * self.h, bias=False)
        self.proj = nn.Linear(self.E * self.h, self.d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        E, k, N = self.E, self.k, B * T
        S = max(1, min(self.chunk, N * k // E))
        nc = -(-N * k // S) + E
        x = x.reshape(N, d)
        logits = self.router(x).float()
        probs = logits.softmax(-1)
        q = None
        if self.ebias is None:
            top, eid = logits.topk(k, dim=-1)
        else:
            adj = logits + self.ebias
            atop, eid = adj.topk(k, dim=-1)
            top = logits.gather(-1, eid)
            if self.qmode and self.training:
                # запас эксперта: на сколько (в единицах логита) его надо опустить, чтобы он получал ровно N·k/E токенов;
                # отрицательный — на сколько поднять. Это (N·k/E)-й по величине отступ от порога входа в top-k.
                with torch.no_grad():
                    q = (adj.detach() - atop[:, -1:].detach()).kthvalue(N - N * k // E + 1, 0).values
        gate = top.softmax(-1) * k  # в среднем 1 на эксперта, как у обычного MLP
        if self.floor > 0:
            gate = gate * (1 - self.floor) + self.floor
        gate = gate.flatten()
        eid = eid.flatten()
        if self.cap > 0 and self.training:  # на оценке и генерации — без отбрасывания
            return self.forward_cap(x, B, T, logits, probs, gate, eid, q)
        if self.impl == "triton" and x.is_cuda and self.modern and moe_triton is not None:
            return self.forward_triton(x, B, T, logits, probs, gate, eid, q)
        if self.impl == "grouped":
            return self.forward_grouped(x, B, T, logits, probs, gate, eid, q)
        order = eid.argsort(stable=True)
        eid_s, tok_s = eid[order], order // k
        counts = torch.zeros(E, dtype=torch.long, device=x.device).index_add_(0, eid, torch.ones_like(eid))  # без синхронизации
        ends = ((counts + S - 1) // S * S).cumsum(0)          # конец очереди каждого эксперта (кратен S)
        dest = (ends - (counts + S - 1) // S * S)[eid_s] + torch.arange(N * k, device=x.device) - (counts.cumsum(0) - counts)[eid_s]
        idx = torch.full((nc * S,), N, device=x.device, dtype=torch.long)
        idx[dest] = tok_s
        ce = torch.bucketize(torch.arange(nc, device=x.device) * S, ends, right=True).clamp_(max=E - 1)  # эксперт куска
        w1 = self.fc.weight.view(E, self.h, d)
        w2 = self.proj.weight.view(d, E, self.h)
        if torch.is_autocast_enabled():
            dt = torch.get_autocast_dtype("cuda")
            x, w1, w2 = x.to(dt), w1.to(dt), w2.to(dt)
        hid = torch.bmm(torch.cat([x, x.new_zeros(1, d)]).index_select(0, idx).view(nc, S, d), w1.index_select(0, ce).transpose(1, 2))
        hid = hid.relu_().square() if self.modern else F.gelu(hid)
        g = hid.new_zeros(nc * S)
        g[dest] = gate[order].to(hid.dtype)
        y = torch.bmm(hid * g.view(nc, S, 1), w2.index_select(1, ce).permute(1, 2, 0))
        out = self._combine(y.reshape(-1, d), dest, order, N)
        # штраф Switch Transformer: E · Σ (доля токенов эксперта × средняя вероятность эксперта); минимум 1 при равной загрузке
        aux = self._aux(counts, N * k, probs)
        # gmass — сумма весов эксперта: загрузка «по весу», а не по числу выборов
        st = {"aux": aux, "counts": counts, "gmass": gate.new_zeros(E).index_add_(0, eid, gate.detach())}
        if q is not None:
            st["q"] = q
        if self.z_on:
            st["z"] = logits.logsumexp(-1).square().mean()
        return out.view(B, T, d), st, probs

    def _combine(self, rows, dest, order, N):
        """Выход токена = сумма его k взвешенных строк. rows (R,d) — выходы экспертов по строкам раскладки,
        dest — строка каждой пары в порядке order. Сбор k строк и сумма в FP32 вместо index_add_ в bf16:
        у index_add_ на GPU порядок сложения случаен, и при 7 битах мантиссы одинаковый вход давал разные
        логиты (до 0.9) и разные ответы от запуска к запуску; так результат воспроизводим и точнее."""
        inv = torch.empty_like(dest)
        inv[order] = dest  # строка пары (токен, j) в исходном порядке
        return rows.index_select(0, inv).view(N, self.k, -1).sum(1, dtype=torch.float32)

    def _aux(self, counts, n, probs):
        """Штраф Switch E·Σ f_i·P_i. f — доли назначений: по микробатчу или (aux_global) по всему прошлому шагу."""
        f = self.gfreq if self.gfreq is not None else counts.float() / n
        return self.E * (f * probs.mean(0)).sum()

    def forward_triton(self, x, B, T, logits, probs, gate, eid, q):
        """Без потерь через ядра Triton (moe_triton.py): сбор строк при загрузке, без кусков и копий весов,
        градиент весов по эксперту без атомарных сложений. Та же математика, что в пути bmm."""
        E, d = self.E, self.d
        if self.q8 is not None:
            out, counts = moe_triton.moe_experts_q8(x.to(torch.bfloat16).contiguous(), *self.q8, eid, gate, self.k)
            return out.view(B, T, d), {"aux": self._aux(counts, eid.numel(), probs), "counts": counts}, probs
        w1 = self.fc.weight.view(E, self.h, d)
        w2 = self.proj.weight.view(d, E, self.h)
        if torch.is_autocast_enabled():
            dt = torch.get_autocast_dtype("cuda")
            x, w1, w2 = x.to(dt), w1.to(dt), w2.to(dt)
        out, counts = moe_triton.moe_experts(x.contiguous(), w1, w2, eid, gate, self.k)
        aux = self._aux(counts, eid.numel(), probs)
        st = {"aux": aux, "counts": counts, "gmass": gate.new_zeros(E).index_add_(0, eid, gate.detach())}
        if q is not None:
            st["q"] = q
        if self.z_on:
            st["z"] = logits.logsumexp(-1).square().mean()
        return out.view(B, T, d), st, probs

    def forward_grouped(self, x, B, T, logits, probs, gate, eid, q):
        """Без потерь через grouped_mm: пары (токен, эксперт) идут подряд по эксперту, offs — концы групп
        (int32 на устройстве). Ни кусков, ни пустых строк дополнения; число строк ровно N·k."""
        E, k, d = self.E, self.k, self.d
        N = B * T
        order = eid.argsort(stable=True)
        counts = torch.zeros(E, dtype=torch.long, device=x.device).index_add_(0, eid, torch.ones_like(eid))
        offs = counts.cumsum(0).to(torch.int32)
        w1 = self.fc.weight.view(E, self.h, d)
        w2 = self.proj.weight.view(d, E, self.h)
        if torch.is_autocast_enabled():
            dt = torch.get_autocast_dtype("cuda")
            x, w1, w2 = x.to(dt), w1.to(dt), w2.to(dt)
        hid = gmm(x.index_select(0, order // k), w1.transpose(1, 2), offs)
        hid = hid.relu_().square() if self.modern else F.gelu(hid)
        y = gmm(hid * gate[order].to(hid.dtype)[:, None], w2.permute(1, 2, 0), offs)
        out = self._combine(y, torch.arange(N * k, device=x.device), order, N)
        aux = self._aux(counts, N * k, probs)
        st = {"aux": aux, "counts": counts, "gmass": gate.new_zeros(E).index_add_(0, eid, gate.detach())}
        if q is not None:
            st["q"] = q
        if self.z_on:
            st["z"] = logits.logsumexp(-1).square().mean()
        return out.view(B, T, d), st, probs

    def forward_cap(self, x, B, T, logits, probs, gate, eid, q):
        """Раскладка с фиксированной вместимостью C мест на эксперта: строки (эксперт, место) идут в один bmm прямо
        с весами экспертов. Назначения сверх C отбрасываются, начиная с самых малых весов; их доля — в st["drop"]."""
        E, k, d = self.E, self.k, self.d
        N = B * T
        C = math.ceil(self.cap * N * k / E)
        # внутри эксперта — по убыванию веса: при переполнении теряются наименее важные для токена назначения
        key = eid + (1 - gate.detach().float() / k).clamp_(0, 0.999)
        # неустойчивая сортировка может по-разному упорядочить равные ключи; под checkpoint пересчёт обязан
        # повторить раскладку (кто отброшен за C), поэтому там — устойчивая
        order = key.argsort(stable=True) if self.stable else key.argsort()
        eid_s, tok_s = eid[order], order // k
        counts = torch.zeros(E, dtype=torch.long, device=x.device).index_add_(0, eid, torch.ones_like(eid))
        pos = torch.arange(N * k, device=x.device) - (counts.cumsum(0) - counts)[eid_s]
        dest = torch.where(pos < C, eid_s * C + pos, E * C)  # лишние — в общую «корзину» за концом
        idx = torch.full((E * C + 1,), N, device=x.device, dtype=torch.long)
        idx[dest] = tok_s
        idx = idx[:E * C]
        w1 = self.fc.weight.view(E, self.h, d)
        w2 = self.proj.weight.view(d, E, self.h)
        if torch.is_autocast_enabled():
            dt = torch.get_autocast_dtype("cuda")
            x, w1, w2 = x.to(dt), w1.to(dt), w2.to(dt)
        hid = torch.bmm(torch.cat([x, x.new_zeros(1, d)]).index_select(0, idx).view(E, C, d), w1.transpose(1, 2))
        hid = hid.relu_().square() if self.modern else F.gelu(hid)
        g = hid.new_zeros(E * C + 1)
        g[dest] = gate[order].to(hid.dtype)
        y = torch.bmm(hid * g[:E * C].view(E, C, 1), w2.permute(1, 2, 0))
        out = self._combine(torch.cat([y.reshape(-1, d), y.new_zeros(1, d)]), dest, order, N)  # корзина — нули
        aux = self._aux(counts, N * k, probs)
        st = {"aux": aux, "counts": counts, "gmass": gate.new_zeros(E).index_add_(0, eid, gate.detach()),
              "drop": (counts - C).clamp(min=0).sum() / (N * k)}
        if q is not None:
            st["q"] = q
        if self.z_on:
            st["z"] = logits.logsumexp(-1).square().mean()
        return out.view(B, T, d), st, probs


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.modern = c.modern
        self.moe = c.n_expert > 0
        if not c.modern:
            self.ln1 = nn.LayerNorm(c.n_embd, bias=False)
            self.ln2 = nn.LayerNorm(c.n_embd, bias=False)
        self.attn, self.mlp = Attn(c), MoE(c) if self.moe else MLP(c)

    def n1(self, x):
        return rms(x) if self.modern else self.ln1(x)

    def n2(self, x):
        return rms(x) if self.modern else self.ln2(x)

    def forward(self, x, cs, cache=None):
        x = x + self.attn(self.n1(x), cs, cache)
        if self.moe:
            y, st, probs = self.mlp(self.n2(x))
            return x + y, st, probs
        return x + self.mlp(self.n2(x)), None, None


class GPTArch(nn.Module):
    act_ckpt = 0  # первые act_ckpt блоков — через checkpoint (только обучение с градиентом); см. set_runtime

    def __init__(self, c: ArchConfig):
        super().__init__()
        self.c = c
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.wpe = None if c.modern else nn.Embedding(c.block_size, c.n_embd)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.lnf = None if c.modern else nn.LayerNorm(c.n_embd, bias=False)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.head.weight = self.wte.weight  # связанные веса у обоих вариантов
        # вход головы уверенности: последний скрытый слой + вероятности роутеров всех слоёв (без градиента в модель)
        self.conf = nn.Linear(c.n_embd + c.n_layer * c.n_expert, 1) if c.conf_head else None
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.n_layer))
        if c.modern:
            hd = c.n_embd // c.n_head
            cos, sin = rope_cache(c.block_size, hd, c.rope_base, "cpu")
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

    def set_runtime(self, moe_impl=None, act_ckpt=None):
        """Выбор реализации, не архитектуры: в cfg и state_dict не пишется, чекпоинты взаимозаменяемы.
        moe_impl — "bmm" (куски, как было), "grouped" (grouped_mm) или "triton" (moe_triton.py; без потерь);
        act_ckpt — сколько первых блоков пересчитывать на обратном проходе вместо хранения активаций.
        None — не менять. → текущие значения."""
        if moe_impl is not None:
            if moe_impl not in ("bmm", "grouped", "triton"):
                raise ValueError(f"moe_impl: bmm|grouped|triton, а не {moe_impl!r}")
            for b in self.blocks:
                if b.moe:
                    b.mlp.impl = moe_impl
        if act_ckpt is not None:
            n = int(act_ckpt)
            if not 0 <= n <= self.c.n_layer:
                raise ValueError(f"act_ckpt: 0..{self.c.n_layer}, а не {act_ckpt!r}")
            self.act_ckpt = n
            for i, b in enumerate(self.blocks):
                if b.moe:
                    b.mlp.stable = i < n
        mo = [b.mlp.impl for b in self.blocks if b.moe]
        return {"moe_impl": mo[0] if mo else "bmm", "act_ckpt": self.act_ckpt}

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def n_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel() + (self.wpe.weight.numel() if self.wpe is not None else 0)
        return n

    def trunk(self, idx, cache=None):
        """→ последний скрытый слой после нормировки (B,T,d) — вход головы, логиты уверенности (B,T) или None,
        статистика MoE или None: aux и z — средние по слоям, counts — (слои × эксперты) число назначений токенов.
        cache (KVCache) → idx — продолжение уже обработанных cache.pos позиций."""
        B, T = idx.shape
        x = self.wte(idx)
        cs = None
        if self.c.modern:
            x = rms(x)
            cs = (self.cos[:, :, :T], self.sin[:, :, :T]) if cache is None else cache.rope(self.cos, self.sin, T)
        else:
            x = x + self.wpe(torch.arange(T, device=idx.device) if cache is None else cache.positions(T, idx.device))
        sts, feats = [], []
        ck = self.act_ckpt if cache is None and self.training and torch.is_grad_enabled() else 0
        for i, b in enumerate(self.blocks):
            if i < ck:
                x, st, probs = checkpoint(b, x, cs, use_reentrant=False)
            else:
                x, st, probs = b(x, cs, None if cache is None else (cache, i))
            if st is not None:
                sts.append(st)
                feats.append(probs.detach().view(B, T, -1))
        x = rms(x) if self.c.modern else self.lnf(x)
        conf = None
        if self.conf is not None:
            conf = self.conf(torch.cat([x.detach().float(), *feats], -1)).float().squeeze(-1)
        moe = None
        if sts:
            moe = {"aux": torch.stack([s["aux"] for s in sts]).mean(), "counts": torch.stack([s["counts"] for s in sts])}
            if "z" in sts[0]:
                moe["z"] = torch.stack([s["z"] for s in sts]).mean()
            for key in ("gmass", "q"):
                if key in sts[0]:
                    moe[key] = torch.stack([s[key] for s in sts])
            if "drop" in sts[0]:
                moe["drop"] = torch.stack([s["drop"] for s in sts]).mean()
        if cache is not None:
            cache.pos += T
        return x, conf, moe

    def forward(self, idx, targets=None, all_logits=False, parts=False):
        """Без targets → логиты. С targets → loss; в режиме train к кросс-энтропии добавляются штраф загрузки
        экспертов и ошибка головы уверенности, в режиме eval возвращается чистая кросс-энтропия.
        parts=True → (loss, словарь слагаемых) для журнала."""
        x, conf, moe = self.trunk(idx)
        if targets is None:
            return self.head(x if all_logits else x[:, -1:])
        if self.c.ce_chunk > 0 and not torch.compiler.is_compiling():
            ce, pred = chunked_ce(x, self.head.weight, targets, self.c.ce_chunk)
        else:
            logits = self.head(x)
            ce = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
            pred = logits.detach().argmax(-1)
        loss, info = ce, {"ce": ce.detach()}
        if moe is not None:
            info["aux"], info["counts"] = moe["aux"].detach(), moe["counts"]
            for key in ("gmass", "q"):
                if key in moe:
                    info[key] = moe[key]
            if "drop" in moe:
                info["drop"] = moe["drop"]
            if self.training:
                loss = loss + self.c.aux_coef * moe["aux"]
            if "z" in moe:
                info["z"] = moe["z"].detach()
                if self.training:
                    loss = loss + self.c.z_coef * moe["z"]
        if conf is not None:
            right = (pred == targets).float()
            w = (targets != -1).float()  # позиции без цели (-1, как в инструктивных данных) не учитываем
            n = w.sum().clamp(min=1)
            bce = (F.binary_cross_entropy_with_logits(conf, right, reduction="none") * w).sum() / n
            info["conf_bce"], info["acc"] = bce.detach(), (right * w).sum() / n
            if self.training:
                loss = loss + bce
        return (loss, info) if parts else loss

    @torch.no_grad()
    def update_expert_bias(self, counts, q=None):
        """Шаг балансировки. counts — (слои × эксперты), сумма назначений за шаг (по всем микробатчам).
        bias_quantile > 0: эксперт вне коридора загрузки сдвигается на долю bias_quantile своего запаса q
        (слои × эксперты, среднее по микробатчам, в единицах логита) — масштаб свой у каждого слоя.
        Иначе bias_balance > 0 (DeepSeek-V3): загрузка ниже средней → +bias_balance, выше → минус."""
        c = counts.float()
        if self.c.aux_global:
            for b, row in zip(self.blocks, c):
                b.mlp.gfreq.copy_(row / row.sum().clamp(min=1))
        if self.c.bias_quantile > 0:
            load = c / c.mean(-1, keepdim=True)
            delta = -self.c.bias_quantile * q * ((load > self.c.bias_band) | (load < 1 / self.c.bias_band))
        elif self.c.bias_balance > 0:
            delta = self.c.bias_balance * torch.sign(c.mean(-1, keepdim=True) - c)
        else:
            return
        for b, d in zip(self.blocks, delta):
            b.mlp.ebias.add_(d)
            if self.c.bias_center:
                b.mlp.ebias.sub_(b.mlp.ebias.mean())

    @torch.no_grad()
    def predict_conf(self, idx):
        """→ логиты (B,T,V) и уверенность (B,T) в [0,1]: оценка вероятности, что самый вероятный токен верен."""
        x, conf, _ = self.trunk(idx)
        return self.head(x), conf.sigmoid()

    @torch.no_grad()
    def step(self, idx, cache):
        """Генерация с KV-кэшем: idx (B,T) — новые токены после cache.pos уже обработанных → логиты последней
        позиции (B,V). Первый вызов — весь промпт, дальше по одному токену."""
        x, _, _ = self.trunk(idx, cache)
        return self.head(x[:, -1])

    def new_cache(self, max_len=None):
        return KVCache(self.c.n_layer, max_len or self.c.block_size)

    def param_groups(self):
        """Матрицы скрытых слоёв (для Muon) отдельно от эмбеддинга и норм (для AdamW)."""
        def is_hidden(n, p):
            return p.ndim == 2 and n.startswith("blocks.") and ".router." not in n

        hidden = [p for n, p in self.named_parameters() if is_hidden(n, p)]
        other = [p for n, p in self.named_parameters() if not is_hidden(n, p)]
        return hidden, other
