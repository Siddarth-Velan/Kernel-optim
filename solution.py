
import torch
import triton
import triton.language as tl
from gdnbench import reference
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


def conv1d_prefill(x, weight):
    B, T, C = x.shape
    K = weight.shape[1]
    BT, BC = 16, 128
    assert C % BC == 0
    y = torch.empty_like(x)
    state = torch.empty((B, C, K), dtype=x.dtype, device=x.device)
    grid = (B, triton.cdiv(T, BT), C // BC)
    _conv_prefill_kernel[grid](x, weight, y, state, T, C=C, K=K, BT=BT, BC=BC)
    return y, state


def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (update in place), weight [C,K] bf16 -> y [B,C] bf16."""
    return reference.conv1d_decode(x, conv_state, weight)


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    return reference.gdn_prefill(qkv, a, b, A_log, dt_bias)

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
    



from gdnbench.backbone import SlotBackbone
from gdnbench.slots import Slots


class Backbone(SlotBackbone):
    def __init__(self, weights, dims):
        super().__init__(weights, dims, Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm))
        self.graphs = {}
        self.static = None

    def prefill(self, input_ids, max_len):
        self.cache = None
        self.cache = self.model.new_cache(input_ids.shape[0], max_len)
        logits = self.model.forward(input_ids, self.cache, self.slots)[:, -1]
        self._load_static(input_ids.shape[0], max_len)
        return logits

    def decode(self, input_ids):
        if self.static is None:
            return self.model.forward(input_ids[:, None], self.cache, self.slots)[:, -1]
        self.static["ids"].copy_(input_ids)
        self.static["pos"].fill_(self.cache.length)
        self.graphs[self.static["key"]].replay()
        self.cache.length += 1
        return self.static["logits"]

    def _load_static(self, batch, max_len):
        pass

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
        pass

    def _capture(self, key):
        pass
