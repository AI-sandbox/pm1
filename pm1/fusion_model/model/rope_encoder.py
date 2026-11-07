import math

import torch as t
import torch.nn as nn
import torch.nn.functional as F


def rotate_half(x: t.Tensor):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return t.cat(
        (-x2, x1), dim=x1.ndim - 1
    )

def apply_rope(q: t.Tensor, k: t.Tensor, cos: t.Tensor, sin: t.Tensor):
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class RoPEMultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        p_drop: float,
        rope_base: int = 10_000.0
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        assert self.head_dim % 2 == 0, "head_dim must be divisible by nhead"

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(p_drop)

        assert d_model % 2 == 0, "d_model must be divisible by even to use RoPE"
        theta = rope_base ** (- 2 * t.arange(0, self.head_dim // 2).float() / self.head_dim)
        self.register_buffer("theta", theta)
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)

    def get_rotation_mat(self, seq: int, device, dtype):
        if self.rope_cos is None or self.rope_cos.shape[-2] != seq or self.rope_cos.device != device or self.rope_cos.dtype != dtype:
            seq_t = t.arange(seq, device=device, dtype=dtype)
            freqs = t.einsum("i,j->ij", seq_t, self.theta) # seq d_model//2
            emb = t.cat((freqs, freqs), dim=-1).to(device) # seq d_model
            self.rope_cos = emb.cos()[None, None, :, :] # 1 1 seq d_model
            self.rope_sin = emb.sin()[None, None, :, :] # 1 1 seq d_model
        return self.rope_cos, self.rope_sin

    def forward(self, x: t.Tensor, src_key_padding_mask: t.Tensor | None = None):
        B, seq, _ = x.shape
        qkv = self.qkv(x) # b seq 3*d_model
        q, k, v = t.chunk(qkv, 3, dim=-1) # b seq d_model

        q = q.view(B, seq, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, seq, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, seq, self.nhead, self.head_dim).transpose(1, 2)

        cos, sin = self.get_rotation_mat(seq, x.device, x.dtype)
        q, k = apply_rope(q, k, cos, sin)

        scale = 1 / math.sqrt(self.head_dim)
        attn = t.matmul(q, k.transpose(-2, -1)) * scale

        if src_key_padding_mask is not None:
            attn = attn.masked_fill(src_key_padding_mask[:, None, None, :], float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = t.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, seq, self.d_model)
        return self.out_proj(out)


class RoPEEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        p_drop: float,
        act: str
    ):
        super().__init__()
        self.attn = RoPEMultiHeadSelfAttention(d_model, nhead, p_drop)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(dim_feedforward, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(p_drop)

    def forward(self, x: t.Tensor, src_key_padding_mask: t.Tensor | None = None) -> t.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), src_key_padding_mask=src_key_padding_mask))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x

class RoPETransformerEncoder(nn.Module):
    def __init__(
        self, 
        num_layers: int,
        d_model: int, 
        nhead: int, 
        dim_feedforward: int, 
        p_drop: float,
        act: str
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            RoPEEncoderLayer(d_model, nhead, dim_feedforward, p_drop, act) for _ in range(num_layers)
        ])
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x: t.Tensor, src_key_padding_mask: t.Tensor | None = None):
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=src_key_padding_mask)
        return self.ln(x)