from __future__ import annotations

import torch
import torch.nn as nn


class IntervalBandGate(nn.Module):
    """
    Lightweight interval-aware band gate.
    Operates on [B, 1, C, H, W], where C is spectral/channel dimension.
    Groups contiguous spectral channels into intervals for stable, interpretable gating.
    """

    def __init__(self, num_bands: int, group_size: int = 4, init_scale: float = 0.0):
        super().__init__()
        self.num_bands = int(num_bands)
        self.group_size = max(1, int(group_size))
        self.num_groups = (self.num_bands + self.group_size - 1) // self.group_size
        self.logits = nn.Parameter(torch.full((self.num_groups,), float(init_scale)))

    def band_weights(self) -> torch.Tensor:
        w = torch.sigmoid(self.logits)
        w = torch.repeat_interleave(w, repeats=self.group_size, dim=0)
        return w[:self.num_bands]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"IntervalBandGate expects [B,1,C,H,W], got {tuple(x.shape)}")
        if x.shape[2] != self.num_bands:
            raise ValueError(f"Expected {self.num_bands} bands, got {x.shape[2]}")
        w = self.band_weights().view(1, 1, self.num_bands, 1, 1).to(device=x.device, dtype=x.dtype)
        return x * w

    def regularization(self) -> torch.Tensor:
        # mild sparsity + avoid fully closed gate collapse
        w = self.band_weights()
        return w.abs().mean()
