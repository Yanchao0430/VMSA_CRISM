from __future__ import annotations

import torch
import torch.nn as nn


class PairLogitMarginLoss(nn.Module):
    """
    Encourage larger margins against specifically confusing mineral pairs.
    Operates directly on logits, which keeps the implementation simple and robust.
    pairs: list of (class_a, class_b) using the *current dense labels*.
    """

    def __init__(self, pairs, margin: float = 0.25):
        super().__init__()
        self.pairs = [(int(a), int(b)) for a, b in pairs]
        self.margin = float(margin)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if logits is None or labels.numel() == 0 or len(self.pairs) == 0:
            return labels.new_tensor(0.0, dtype=torch.float32)
        losses = []
        labels = labels.long()
        for a, b in self.pairs:
            mask_a = labels == a
            if mask_a.any():
                gap = logits[mask_a, a] - logits[mask_a, b]
                losses.append(torch.relu(self.margin - gap).mean())
            mask_b = labels == b
            if mask_b.any():
                gap = logits[mask_b, b] - logits[mask_b, a]
                losses.append(torch.relu(self.margin - gap).mean())
        if len(losses) == 0:
            return labels.new_tensor(0.0, dtype=torch.float32)
        return torch.stack(losses).mean()
