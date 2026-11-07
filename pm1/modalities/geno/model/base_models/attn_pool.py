import math

import torch as t
import torch.nn as nn
from jaxtyping import Bool, Float

NEGINF = -1e4
from .residual_mlp import ResidualMLP


class GtoPAttnPool(nn.Module):
    def __init__(self, d: int, nheads: int, p_drop: float):
        super().__init__()
        assert d % nheads == 0, "d must be divisible by nheads"

        self.d = d
        self.nheads = nheads
        self.d_h = d // nheads

        self.norm_g = nn.LayerNorm(d)
        self.norm_p = nn.LayerNorm(d)

        self.drop = nn.Dropout(p_drop)

        self.q = nn.Linear(d, d, bias=False) # pway query
        self.kv = nn.Linear(d, 2*d, bias=False) # gene keys & values
        self.out = nn.Linear(d, d, bias=False)

        self.res_mlp = ResidualMLP(d, 4*d, p_drop=p_drop)

    def forward(
        self, 
        h_g: Float[t.Tensor, "b g d"],
        h_p: Float[t.Tensor, "b p d"],
        M_pg: Bool[t.Tensor, "p g"]
    ):
        B, G, D = h_g.shape
        P = M_pg.shape[0]

        # attn pool
        g = self.norm_g(h_g)
        p = self.norm_p(h_p)

        q = self.q(p).view(B, P, self.nheads, self.d_h) # b p nheads d_h 
        kv = self.kv(g).view(B, G, 2, self.nheads, self.d_h) # b g 2 nheads d_h
        k, v = kv[:, :, 0], kv[:, :, 1]  # b g nheads d_h

        logits = t.einsum("bgnd,bpnd->bnpg", k, q) / math.sqrt(self.d_h)
        
        mask = M_pg[None, None, :, :].bool() # 1 1 p g
        logits = logits.masked_fill(~mask, NEGINF)
        
        attn = t.softmax(logits, dim=-1) # b n p g
        attn = self.drop(attn)

        attn_h_p = t.einsum("bnpg,bgnd->bpnd", attn, v).reshape(B, P, D)
        attn_h_p = self.out(attn_h_p)

        h_p = h_p + attn_h_p

        return self.res_mlp(h_p)

class PtoGAttnPool(nn.Module):
    def __init__(self, d: int, nheads: int, p_drop: float):
        super().__init__()
        assert d % nheads == 0, "d must be divisible by nheads"

        self.d = d
        self.nheads = nheads
        self.d_h = d // nheads

        self.norm_g = nn.LayerNorm(d)
        self.norm_p = nn.LayerNorm(d)

        self.drop = nn.Dropout(p_drop)

        self.q = nn.Linear(d, d, bias=False) # pway query
        self.kv = nn.Linear(d, 2* d, bias=False) # gene keys & values
        self.out = nn.Linear(d, d, bias=False)

        self.res_mlp = ResidualMLP(d, 4*d, p_drop=p_drop)

    def forward(
        self, 
        h_p: Float[t.Tensor, "b p d"],
        h_g: Float[t.Tensor, "b g d"],
        M_pg: Bool[t.Tensor, "p g"]
    ):
        B, P, D = h_p.shape
        G = M_pg.shape[1]

        # attn pool
        p = self.norm_p(h_p)
        g = self.norm_g(h_g)

        q = self.q(g).view(B, G, self.nheads, self.d_h) # b g nheads d_h 
        kv = self.kv(p).view(B, P, 2, self.nheads, self.d_h) # b p 2 nheads d_h 
        k, v = kv[:, :, 0], kv[:, :, 1] # b p nheads d_h

        logits = t.einsum("bpnd,bgnd->bngp", k, q) / math.sqrt(self.d_h)
        
        mask = M_pg.T[None, None, :, :].bool() # 1 1 g p
        logits = logits.masked_fill(~mask, NEGINF)
        
        attn = t.softmax(logits, dim=-1)
        attn = self.drop(attn)

        attn_h_g = t.einsum("bngp,bpnd->bgnd", attn, v).reshape(B, G, D)
        attn_h_g = self.out(attn_h_g)

        h_g = h_g + attn_h_g

        return self.res_mlp(h_g)

class SNPAttnPool(nn.Module):
    def __init__(self, d: int, nheads: int, p_drop: float):
        super().__init__()
        assert d % nheads == 0, "d must be divisible by nheads"

        self.d = d
        self.nheads = nheads
        self.d_h = d // nheads

        self.norm_snp = nn.LayerNorm(d)
        self.norm_g = nn.LayerNorm(d)

        self.drop = nn.Dropout(p_drop)

        self.q = nn.Linear(d, d, bias=False) # gene query
        self.kv = nn.Linear(d, 2 * d, bias=False) # snp keys & values
        self.out = nn.Linear(d, d, bias=False)

        self.res_mlp = ResidualMLP(d, 4*d, p_drop=p_drop)

    def forward(
        self, 
        h_snp: Float[t.Tensor, "b g seq d"],
        h_g: Float[t.Tensor, "b g d"],
        snp_mask: Bool[t.Tensor, "b g s"],
    ):
        B, G, S, D = h_snp.shape

        snp = self.norm_snp(h_snp)
        g = self.norm_g(h_g)

        q = self.q(g).view(B, G, self.nheads, self.d_h) # b g nheads d_h 
        kv = self.kv(snp).view(B, G, S, 2, self.nheads, self.d_h) # b g seq 2 nheads d_h
        k, v = kv[..., 0, :, :], kv[..., 1, :, :]  # b g seq nheads d_h

        logits = t.einsum("bgshd,bghd->bghs", k, q) / math.sqrt(self.d_h)
        logits = logits.masked_fill(~snp_mask.unsqueeze(2), NEGINF) # mask non-snps
        
        attn = t.softmax(logits, dim=-1)
        attn = self.drop(attn)

        attn_h_g = t.einsum("bghs,bgshd->bghd", attn, v).reshape(B, G, D)
        attn_h_g = self.out(attn_h_g)

        h_g = h_g + attn_h_g

        return self.res_mlp(h_g)