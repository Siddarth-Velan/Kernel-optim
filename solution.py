import dataclasses

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from gdnbench.backbone import SlotBackbone
from gdnbench.model import Cache, rmsnorm_zc, rotate_half
from gdnbench.slots import Slots


@triton.jit
def _conv_prefill_kernel(x_ptr, w_ptr, y_ptr, st_ptr, T,
                         C: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    b = tl.program_id(0)
    pt = tl.program_id(1)
    pc = tl.program_id(2)
    t = pt * BT + tl.arange(0, BT)
    c = pc * BC + tl.arange(0, BC)
    x_seq = x_ptr + b * T * C
    acc = tl.zeros([BT, BC], dtype=tl.float32)
    for j in tl.static_range(K):
        ts = t - (K - 1) + j
        ok = (ts >= 0) & (ts < T)
        xj = tl.load(x_seq + ts[:, None] * C + c[None, :], mask=ok[:, None], other=0.0)
        wj = tl.load(w_ptr + c * K + j)
        acc += xj.to(tl.float32) * wj.to(tl.float32)[None, :]
    y = acc / (1.0 + tl.exp(-acc))
    tl.store(y_ptr + b * T * C + t[:, None] * C + c[None, :], y.to(tl.bfloat16), mask=(t < T)[:, None])

    if pt == tl.num_programs(1) - 1:
        for j in tl.static_range(K):
            src = T - K + j
            v = tl.load(x_seq + src * C + c, mask=(c < C) & (src >= 0), other=0.0)
            tl.store(st_ptr + b * C * K + c * K + j, v)


def conv1d_prefill(x, weight, state_out=None):
    B, T, C = x.shape
    K = weight.shape[1]
    BT, BC = 16, 128
    assert C % BC == 0
    y = torch.empty_like(x)
    state = torch.empty((B, C, K), dtype=x.dtype, device=x.device) if state_out is None else state_out
    grid = (B, triton.cdiv(T, BT), C // BC)
    _conv_prefill_kernel[grid](x, weight, y, state, T, C=C, K=K, BT=BT, BC=BC)
    return y, state


@triton.jit
def _conv_decode_kernel(x_ptr, st_ptr, w_ptr, y_ptr, C: tl.constexpr, K: tl.constexpr, BC: tl.constexpr):
    b = tl.program_id(0)
    pc = tl.program_id(1)
    c = pc * BC + tl.arange(0, BC)
    base = st_ptr + b * C * K + c * K
    acc = tl.zeros([BC], dtype=tl.float32)
    for j in tl.static_range(K - 1):
        v = tl.load(base + j + 1)
        tl.store(base + j, v)
        acc += v.to(tl.float32) * tl.load(w_ptr + c * K + j).to(tl.float32)
    xv = tl.load(x_ptr + b * C + c)
    tl.store(base + K - 1, xv)
    acc += xv.to(tl.float32) * tl.load(w_ptr + c * K + K - 1).to(tl.float32)
    y = acc / (1.0 + tl.exp(-acc))
    tl.store(y_ptr + b * C + c, y.to(tl.bfloat16))


def conv1d_decode(x, conv_state, weight):
    B, C = x.shape
    K = weight.shape[1]
    BC = 128
    y = torch.empty_like(x)
    _conv_decode_kernel[(B, C // BC)](x, conv_state, weight, y, C=C, K=K, BC=BC)
    return y


@triton.jit
def _prefill_chunk_kernel(qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
                          u_ptr, w_ptr, aqk_ptr, gc_ptr, T, NT,
                          H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    ci = tl.program_id(0)
    bh = tl.program_id(1)
    bi = bh // H
    h = bh % H
    r = tl.arange(0, BT)
    t = ci * BT + r
    m = t < T
    dc = tl.arange(0, D)
    row = (bi * T + t) * (3 * H * D)
    q = tl.load(qkv_ptr + row[:, None] + h * D + dc[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    k = tl.load(qkv_ptr + row[:, None] + (H + h) * D + dc[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    v = tl.load(qkv_ptr + row[:, None] + (2 * H + h) * D + dc[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None] * (D ** -0.5)
    k = k * tl.rsqrt(tl.sum(k * k, axis=1) + 1e-6)[:, None]
    av = tl.load(a_ptr + (bi * T + t) * H + h, mask=m, other=0.0).to(tl.float32)
    bv = tl.load(b_ptr + (bi * T + t) * H + h, mask=m, other=0.0).to(tl.float32)
    x = av + tl.load(dt_bias_ptr + h)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    g = tl.where(m, -tl.exp(tl.load(A_log_ptr + h)) * sp, 0.0)
    beta = tl.where(m, tl.sigmoid(bv), 0.0)
    gc = tl.cumsum(g, 0)
    ri = r[:, None]
    cj = r[None, :]
    diff = gc[:, None] - gc[None, :]
    kb = k * beta[:, None]
    low = ri > cj
    A = tl.where(low, tl.dot(kb, tl.trans(k)) * tl.exp(tl.where(low, diff, 0.0)), 0.0)
    HB: tl.constexpr = BT // 2
    same = (ri // HB) == (cj // HB)
    Ad = tl.where(same, A, 0.0)
    Tm = tl.where(ri == cj, 1.0, 0.0)
    for i in range(1, HB):
        sel = (ri % HB) == i
        lrow = tl.sum(tl.where(sel, Ad, 0.0), axis=0)
        new = tl.where((r % HB) == i, 1.0, 0.0) - tl.sum(lrow[:, None] * Tm, axis=0)
        Tm = tl.where(sel, tl.where(same, new[None, :], 0.0), Tm)
    Ao = tl.where(same, 0.0, A)
    Tm = Tm - tl.dot(tl.dot(Tm, Ao, input_precision="ieee"), Tm, input_precision="ieee")
    eg = tl.exp(gc)
    u = tl.dot(Tm, v * beta[:, None])
    w = tl.dot(Tm, kb * eg[:, None])
    lowd = ri >= cj
    aqk = tl.where(lowd, tl.dot(q, tl.trans(k)) * tl.exp(tl.where(lowd, diff, 0.0)), 0.0)
    o = (bh * NT * BT + t)[:, None] * D + dc[None, :]
    tl.store(u_ptr + o, u)
    tl.store(w_ptr + o, w)
    tl.store(aqk_ptr + (bh * NT * BT + t)[:, None] * BT + cj, aqk)
    tl.store(gc_ptr + bh * NT * BT + t, gc)


@triton.jit
def _prefill_state_kernel(qkv_ptr, u_ptr, w_ptr, aqk_ptr, gc_ptr, o_ptr, S_ptr, T, NT,
                          H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr):
    bh = tl.program_id(0)
    vb = tl.program_id(1)
    bi = bh // H
    h = bh % H
    r = tl.arange(0, BT)
    dc = tl.arange(0, D)
    vc = vb * BV + tl.arange(0, BV)
    S = tl.zeros([D, BV], dtype=tl.float32)
    for ci in range(NT):
        rows = bh * NT * BT + ci * BT + r
        t = ci * BT + r
        m = t < T
        row = (bi * T + t) * (3 * H * D)
        q = tl.load(qkv_ptr + row[:, None] + h * D + dc[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        k = tl.load(qkv_ptr + row[:, None] + (H + h) * D + dc[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=1) + 1e-6)[:, None] * (D ** -0.5)
        k = k * tl.rsqrt(tl.sum(k * k, axis=1) + 1e-6)[:, None]
        gc = tl.load(gc_ptr + rows)
        glast = tl.load(gc_ptr + bh * NT * BT + ci * BT + BT - 1)
        w = tl.load(w_ptr + rows[:, None] * D + dc[None, :])
        u = tl.load(u_ptr + rows[:, None] * D + vc[None, :])
        aq = tl.load(aqk_ptr + rows[:, None] * BT + r[None, :])
        vn = u - tl.dot(w, S)
        o = tl.dot(q * tl.exp(gc)[:, None], S) + tl.dot(aq, vn)
        S = S * tl.exp(glast) + tl.dot(tl.trans(k * tl.exp(glast - gc)[:, None]), vn)
        tl.store(o_ptr + ((bi * T + t) * H + h)[:, None] * D + vc[None, :], o.to(tl.bfloat16), mask=(t < T)[:, None])
    tl.store(S_ptr + (bh * D + dc)[:, None] * D + vc[None, :], S)


def gdn_prefill(qkv, a, b, A_log, dt_bias, state_out=None):
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    BT, BV = 32, 32
    NT = triton.cdiv(T, BT)
    f32 = dict(dtype=torch.float32, device=qkv.device)
    u = torch.empty(B * H, NT * BT, D, **f32)
    w = torch.empty_like(u)
    aqk = torch.empty(B * H, NT * BT, BT, **f32)
    gc = torch.empty(B * H, NT * BT, **f32)
    _prefill_chunk_kernel[(NT, B * H)](qkv, a, b, A_log, dt_bias, u, w, aqk, gc, T, NT,
                                       H=H, D=D, BT=BT, num_warps=8)
    o = torch.empty(B, T, H, D, dtype=qkv.dtype, device=qkv.device)
    S = torch.empty(B, H, D, D, **f32) if state_out is None else state_out
    _prefill_state_kernel[(B * H, D // BV)](qkv, u, w, aqk, gc, o, S, T, NT,
                                            H=H, D=D, BT=BT, BV=BV, num_warps=4, num_stages=1)
    return o, S

@triton.jit
def _decode_kernel(qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr, S_ptr, o_ptr,  H: tl.constexpr, D: tl.constexpr, BV: tl.constexpr):
    bi = tl.program_id(0)
    h = tl.program_id(1)
    cb = tl.program_id(2)
    rows = tl.arange(0, D)
    cols = cb*BV + tl.arange(0, BV) 
    row = bi * (3 * H * D)
    base = (bi*H + h) * D*D
    s_off = base + rows[:, None]*D + cols[None, :]
    s = tl.load(S_ptr + s_off) 
    q_off = row + h*D + rows
    k_off = row + (H+h)*D + rows
    v_off = row + (2*H + h)*D + cols
    o_off = (bi*H + h)*D + cols
    q = tl.load(qkv_ptr + q_off).to(tl.float32)
    k = tl.load(qkv_ptr + k_off).to(tl.float32)
    v = tl.load(qkv_ptr + v_off).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q*q, axis = 0) + 1e-6) * (D ** -0.5)
    k = k * tl.rsqrt(tl.sum(k*k, axis = 0) + 1e-6)
    a = tl.load(a_ptr + bi*H + h).to(tl.float32)
    b = tl.load(b_ptr + bi*H + h).to(tl.float32)
    A_log = tl.load(A_log_ptr  + h)
    dt_bias = tl.load(dt_bias_ptr + h)
    g = -tl.exp(A_log) * tl.where(a+dt_bias >20.0, a+dt_bias, tl.log(1 + tl.exp(a + dt_bias)))
    beta = tl.sigmoid(b)
    s *= tl.exp(g)
    kS = tl.sum(s * k[:, None], axis = 0)
    delta = beta*(v - kS)
    s += k[:, None]*delta[None, :]
    o = tl.sum(s * q[:, None], axis = 0)
    tl.store(o_ptr + o_off, o.to(tl.bfloat16))
    tl.store(S_ptr + s_off, s)

def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    B, H, D ,_ = state.shape
    BV = 32
    o = torch.empty((B, H, D), dtype = qkv.dtype, device=qkv.device)
    grid = (B, H, D//BV)
    _decode_kernel[grid](qkv, a, b, A_log, dt_bias, state, o, H, D, BV)
    return o
    
@triton.jit
def _rmsnorm_kernel(x_ptr, z_ptr, w_ptr, y_ptr, eps, D: tl.constexpr):
    pid = tl.program_id(axis = 0)
    b_start = pid * D
    offsets = b_start  + tl.arange(0, D)
    x = tl.load(x_ptr + offsets).to(tl.float32)
    z = tl.load(z_ptr + offsets).to(tl.float32)
    cols = tl.arange(0, D)
    w = tl.load(w_ptr + cols)
    x_m = tl.sum(x*x, axis = 0)/D
    y = w  * x * (tl.rsqrt(x_m + eps))*(z / (1 + tl.exp(-z)))
    tl.store(y_ptr + offsets, y.to(tl.bfloat16))    

def gated_rmsnorm(x, z, weight, eps):
    y = torch.empty_like(x)
    N, D = x.shape
    _rmsnorm_kernel[(N,)](x, z, weight, y, eps, D=D)
    return y


@triton.jit
def _attn_split_kernel(q_ptr, k_ptr, v_ptr, pos_ptr, po_ptr, pm_ptr, pl_ptr, max_len, NS, scale,
                       NH: tl.constexpr, KVH: tl.constexpr, HD: tl.constexpr, G: tl.constexpr,
                       GP: tl.constexpr, SPLIT: tl.constexpr, BN: tl.constexpr):
    bk = tl.program_id(0)
    sp = tl.program_id(1)
    b = bk // KVH
    kh = bk % KVH
    n = tl.load(pos_ptr) + 1
    g = tl.arange(0, GP)
    d = tl.arange(0, HD)
    gm = g < G
    q = tl.load(q_ptr + ((b * NH + kh * G + g) * HD)[:, None] + d[None, :], mask=gm[:, None], other=0.0)
    m = tl.full([GP], float("-inf"), dtype=tl.float32)
    l = tl.zeros([GP], dtype=tl.float32)
    acc = tl.zeros([GP, HD], dtype=tl.float32)
    kv = (b * KVH + kh) * max_len * HD
    start = sp * SPLIT
    end = tl.minimum(start + SPLIT, n)
    for s0 in range(start, end, BN):
        j = s0 + tl.arange(0, BN)
        jm = j < end
        k = tl.load(k_ptr + kv + j[:, None] * HD + d[None, :], mask=jm[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(jm[None, :], s, float("-inf"))
        mn = tl.maximum(m, tl.max(s, axis=1))
        al = tl.exp(m - mn)
        p = tl.exp(s - mn[:, None])
        l = l * al + tl.sum(p, axis=1)
        v = tl.load(v_ptr + kv + j[:, None] * HD + d[None, :], mask=jm[:, None], other=0.0)
        acc = acc * al[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = mn
    row = (b * NH + kh * G + g) * NS + sp
    tl.store(po_ptr + row[:, None] * HD + d[None, :], acc, mask=gm[:, None])
    tl.store(pm_ptr + row, m, mask=gm)
    tl.store(pl_ptr + row, l, mask=gm)


@triton.jit
def _attn_merge_kernel(po_ptr, pm_ptr, pl_ptr, o_ptr, NS, HD: tl.constexpr, NSP: tl.constexpr):
    bh = tl.program_id(0)
    i = tl.arange(0, NSP)
    d = tl.arange(0, HD)
    im = i < NS
    m = tl.load(pm_ptr + bh * NS + i, mask=im, other=float("-inf"))
    l = tl.load(pl_ptr + bh * NS + i, mask=im, other=0.0)
    mx = tl.max(m, axis=0)
    w = tl.where(im & (m > float("-inf")), tl.exp(m - mx), 0.0)
    po = tl.load(po_ptr + (bh * NS + i)[:, None] * HD + d[None, :], mask=im[:, None], other=0.0)
    o = tl.sum(po * w[:, None], axis=0) / tl.sum(l * w, axis=0)
    tl.store(o_ptr + bh * HD + d, o.to(tl.bfloat16))


def decode_attention(q, K, V, pos, scale, SPLIT=128, BN=32):
    B, NH, _, HD = q.shape
    KVH, max_len = K.shape[1], K.shape[2]
    G = NH // KVH
    NS = triton.cdiv(max_len, SPLIT)
    po = torch.empty(B * NH * NS, HD, dtype=torch.float32, device=q.device)
    pm = torch.empty(B * NH * NS, dtype=torch.float32, device=q.device)
    pl = torch.empty_like(pm)
    _attn_split_kernel[(B * KVH, NS)](q, K, V, pos, po, pm, pl, max_len, NS, scale,
                                      NH=NH, KVH=KVH, HD=HD, G=G, GP=16, SPLIT=SPLIT, BN=BN, num_warps=4, num_stages=2)
    o = torch.empty(B, NH, HD, dtype=q.dtype, device=q.device)
    _attn_merge_kernel[(B * NH,)](po, pm, pl, o, NS, HD=HD, NSP=triton.next_power_of_2(NS))
    return o


class Backbone(SlotBackbone):
    def __init__(self, weights, dims):
        super().__init__(weights, dims, Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm))
        self.graphs = {}
        self.static = None
        self.live = False

    def prefill(self, input_ids, max_len):
        B, T = input_ids.shape
        self.cache = None
        self.live = max_len > T
        if not self.live:
            self._drop_static()
            self.cache = self.model.new_cache(B, max_len)
            return self.model.forward(input_ids, self.cache, self.slots)[:, -1]
        self._load_static(B, max_len)
        st = self.static
        self.cache = Cache(batch=B, max_len=max_len, k=dict(st["k"]), v=dict(st["v"]))
        ci, gi = iter(self.model.dims.gdn_layers), iter(self.model.dims.gdn_layers)
        slots = dataclasses.replace(
            self.slots,
            conv1d_prefill=lambda x, w: conv1d_prefill(x, w, st["conv"][next(ci)]),
            gdn_prefill=lambda *a: gdn_prefill(*a, state_out=st["ssm"][next(gi)]))
        return self.model.forward(input_ids, self.cache, slots)[:, -1]

    def decode(self, input_ids):
        if not self.live:
            return self.model.forward(input_ids[:, None], self.cache, self.slots)[:, -1]
        self.static["ids"].copy_(input_ids)
        self.static["pos"].fill_(self.cache.length)
        self.graphs[self.static["key"]].replay()
        self.cache.length += 1
        return self.static["logits"]

    def _drop_static(self):
        if self.static is not None:
            self.graphs.clear()
            self.static = None
            torch.cuda.empty_cache()

    def _load_static(self, batch, max_len):
        key = (batch, max_len)
        if self.static is None or self.static["key"] != key:
            self._drop_static()
            self.static = self._alloc_static(batch, max_len)
            self._capture(key)

    def _alloc_static(self, batch, max_len):
        d = self.model.dims
        dev, dt = self.model.device, self.model.dtype
        st = {
            "key": (batch, max_len),
            "ids": torch.zeros(batch, dtype=torch.long, device=dev),
            "pos": torch.zeros(1, dtype=torch.long, device=dev),
            "logits": torch.empty(batch, d.vocab, dtype=dt, device=dev),
            "conv": {}, "ssm": {}, "k": {}, "v": {},
        }
        for i in d.gdn_layers:
            st["conv"][i] = torch.zeros(batch, d.conv_dim, d.conv_k, dtype=dt, device=dev)
            st["ssm"][i] = torch.zeros(batch, d.lin_heads, d.lin_dk, d.lin_dv, dtype=torch.float32, device=dev)
        for i in d.attn_layers:
            st["k"][i] = torch.zeros(batch, d.n_kv_heads, max_len, d.head_dim, dtype=dt, device=dev)
            st["v"][i] = torch.zeros_like(st["k"][i])
        return st

    def _step(self):
        m, d, st, sl = self.model, self.model.dims, self.static, self.slots
        B = st["ids"].shape[0]
        pos = st["pos"]
        h = F.embedding(st["ids"][:, None], m.embed)
        freqs = pos.float()[:, None] * m.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(m.dtype), emb.sin().to(m.dtype)
        for i, L in enumerate(m.layers):
            r = h
            x = rmsnorm_zc(h, L["in_norm"], d.eps)
            if L["type"] == "linear_attention":
                qkv = F.linear(x, L["qkv"])
                z = F.linear(x, L["z"])
                b = F.linear(x, L["b"])
                a = F.linear(x, L["a"])
                q1 = sl.conv1d_decode(qkv[:, 0].contiguous(), st["conv"][i], L["conv_w"])
                o = sl.gdn_decode(q1.contiguous(), a[:, 0].contiguous(), b[:, 0].contiguous(), L["A_log"], L["dt_bias"],
                                  st["ssm"][i])
                y = sl.gated_rmsnorm(o.reshape(-1, d.lin_dv).contiguous(), z.reshape(-1, d.lin_dv), L["norm_w"], d.eps)
                x = F.linear(y.reshape(B, 1, -1), L["out"])
            else:
                qg = F.linear(x, L["q"]).view(B, 1, d.n_heads, 2 * d.head_dim)
                q, gate = qg.chunk(2, dim=-1)
                gate = gate.reshape(B, 1, -1)
                q = rmsnorm_zc(q, L["q_norm"], d.eps).transpose(1, 2)
                k = rmsnorm_zc(F.linear(x, L["k"]).view(B, 1, d.n_kv_heads, d.head_dim), L["k_norm"], d.eps).transpose(1, 2)
                v = F.linear(x, L["v"]).view(B, 1, d.n_kv_heads, d.head_dim).transpose(1, 2)
                rd = d.rotary_dim
                c, s = cos[None, None], sin[None, None]
                q = torch.cat((q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]), dim=-1)
                k = torch.cat((k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]), dim=-1)
                st["k"][i].index_copy_(2, pos, k)
                st["v"][i].index_copy_(2, pos, v)
                out = decode_attention(q.contiguous(), st["k"][i], st["v"][i], pos, d.head_dim ** -0.5)
                out = out.reshape(B, 1, -1)
                out = out * torch.sigmoid(gate)
                x = F.linear(out, L["o"])
            h = r + x
            r = h
            x = rmsnorm_zc(h, L["post_norm"], d.eps)
            x = F.linear(F.silu(F.linear(x, L["gate"])) * F.linear(x, L["up"]), L["down"])
            h = r + x
        h = rmsnorm_zc(h, m.final_norm, d.eps)
        st["logits"].copy_(F.linear(h, m.embed)[:, 0])

    def _capture(self, key):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._step()
        self.graphs[key] = g
