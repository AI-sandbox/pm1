import torch.nn as nn
import torch as t
from jaxtyping import Float
import math

class FourierPosEnc(nn.Module):
    def __init__(self, d_snp: int, f_min: float = .05, f_max: float = 2.0):
        super().__init__()
        self.d_snp = d_snp
        
        K = d_snp // 2
        freqs = t.logspace(math.log10(f_min), math.log10(f_max), steps=K) # K
        self.register_buffer("freqs", freqs)

    def forward(self, pos: Float[t.Tensor, "b g seq"]):
        x = pos.unsqueeze(-1) # b g seq
        angles = 2 * math.pi * x / self.freqs # b g seq K

        pe = t.cat([t.sin(angles), t.cos(angles)], dim=-1) # b g seq 2K

        return pe