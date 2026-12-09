import torch.nn as nn
from typing import Optional

class ResidualMLP(nn.Module):
    def __init__(self, d, d_hidden, p_drop: Optional[float] = None):
        super().__init__()
        self.norm = nn.LayerNorm(d)

        drop = nn.Identity() if (p_drop is None or p_drop <= 0.0) else nn.Dropout(p_drop)
        self.ff = nn.Sequential(
            nn.Linear(d, d_hidden),
            nn.GELU(),
            drop,
            nn.Linear(d_hidden, d),
            drop,
        )

    def forward(self, x):
        return x + self.ff(self.norm(x))