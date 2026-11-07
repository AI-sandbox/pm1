import torch as t
import torch.nn as nn


class PhenoHead(nn.Module):
    """Per-phenotype head: attention-pools pathway embeddings then applies an MLP.

    Keys are projected from pathway embeddings; the query is a per-phenotype
    learned vector.  Attention weights are therefore input-dependent and
    phenotype-specific.
    """
    def __init__(self, d_zp: int, p_drop: float):
        super().__init__()
        self.scale = d_zp ** -0.5
        self.q = nn.Parameter(t.randn(d_zp))          # per-phenotype query
        self.k_proj = nn.Linear(d_zp, d_zp, bias=False)  # projects z to keys
        self.ln = nn.LayerNorm(d_zp)
        # self.fc1 = nn.Linear(d_zp, d_zp)
        # self.act = nn.GELU()
        self.attn_drop = nn.Dropout(p_drop)
        #self.drop = nn.Dropout(p_drop)
        #self.fc2 = nn.Linear(d_zp, 1)
        self.linear_proj = nn.Linear(d_zp, 1)

    @t.compiler.disable
    def forward(self, z: t.Tensor) -> t.Tensor:
        # z: (B, n_pways, d_zp)
        z = self.ln(z)
        k = self.k_proj(z)                                   # (B, n_pways, d_zp)
        attn = self.attn_drop(t.softmax((k @ self.q) * self.scale, dim=1))  # (B, n_pways)
        pooled = (attn.unsqueeze(-1) * z).sum(dim=1)                         # (B, d_zp)
        # return self.fc2(self.drop(self.act(self.fc1(pooled))))
        return self.linear_proj(pooled)
