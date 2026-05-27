from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeBank(nn.Module):
    def __init__(self, num_classes: int, feat_dim: int, momentum: float = 0.95, temperature: float = 0.07):
        super().__init__()
        self.num_classes = int(num_classes)
        self.feat_dim = int(feat_dim)
        self.momentum = float(momentum)
        self.temperature = float(temperature)
        self.register_buffer("prototypes", torch.zeros(self.num_classes, self.feat_dim))
        self.register_buffer("initialized", torch.zeros(self.num_classes, dtype=torch.bool))

    @torch.no_grad()
    def update(self, feats: torch.Tensor, labels: torch.Tensor):
        feats = F.normalize(feats.detach(), dim=1)
        labels = labels.detach().long()
        for cls in labels.unique().tolist():
            cls = int(cls)
            m = labels == cls
            if m.sum() == 0:
                continue
            center = F.normalize(feats[m].mean(dim=0), dim=0)
            if not self.initialized[cls]:
                self.prototypes[cls] = center
                self.initialized[cls] = True
            else:
                proto = self.momentum * self.prototypes[cls] + (1.0 - self.momentum) * center
                self.prototypes[cls] = F.normalize(proto, dim=0)

    def loss(self, feats: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        feats = F.normalize(feats, dim=1)
        labels = labels.long()
        self.update(feats, labels)
        if not bool(self.initialized.any()):
            return feats.new_tensor(0.0)
        protos = F.normalize(self.prototypes, dim=1)
        logits = feats @ protos.t()
        logits = logits / self.temperature
        return F.cross_entropy(logits, labels)
