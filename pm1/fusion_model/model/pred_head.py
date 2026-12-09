import torch as t
import torch.nn as nn

class PredHead(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, p_drop: float = 0.1):
        super().__init__()
        #self.model = nn.Sequential(
        #    nn.LayerNorm(d_in),
        #    nn.Linear(d_in, d_hidden),
        #    nn.GELU(),
        #    nn.Dropout(p_drop),
        #    nn.Linear(d_hidden, 1),
        #)
        self.model = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, 1),
        )

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.model(x)
