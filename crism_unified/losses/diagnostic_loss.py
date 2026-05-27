from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_phyllo_interval_targets(canonical_labels: list[int], num_intervals: int) -> torch.Tensor:
    """
    Soft interval priors for the phyllosilicate subset.
    Intervals are assumed to be ordered approximately as:
      0: ~1.4 µm hydration/OH overtone
      1: ~1.9 µm H2O
      2: ~2.19-2.23 µm Al-OH
      3: ~2.24-2.28 µm transition / shoulder
      4: ~2.29-2.32 µm Fe/Mg-OH
      5: ~2.33-2.37 µm Fe/Mg/serpentine-chlorite tail
      6: ~2.38-2.43 µm longer-wave shoulder

    These are intentionally soft emphasis profiles rather than hard rules.
    """
    base = {
        6:  [0.10, 0.12, 0.05, 0.08, 0.36, 0.22, 0.07],  # Fe smectite
        7:  [0.10, 0.12, 0.04, 0.06, 0.28, 0.32, 0.08],  # Mg smectite
        10: [0.08, 0.06, 0.03, 0.06, 0.22, 0.42, 0.13],  # Serpentine
        14: [0.11, 0.11, 0.35, 0.20, 0.12, 0.06, 0.05],  # Beidellite
        15: [0.13, 0.06, 0.38, 0.24, 0.08, 0.06, 0.05],  # Kaolinite
        23: [0.10, 0.07, 0.34, 0.22, 0.13, 0.08, 0.06],  # Illite
        31: [0.08, 0.07, 0.05, 0.10, 0.25, 0.33, 0.12],  # Chlorite
    }
    rows = []
    for c in canonical_labels:
        v = base.get(int(c), None)
        if v is None:
            vec = [1.0 / max(1, num_intervals)] * num_intervals
        else:
            if len(v) != num_intervals:
                if len(v) > num_intervals:
                    vec = v[:num_intervals]
                else:
                    vec = v + [0.0] * (num_intervals - len(v))
            else:
                vec = v
        rows.append(vec)
    t = torch.tensor(rows, dtype=torch.float32)
    t = t / t.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return t


class ClassAwareDiagnosticLoss(nn.Module):
    def __init__(self, class_targets: torch.Tensor, loss_type: str = "smoothl1"):
        super().__init__()
        self.register_buffer("class_targets", class_targets.float())
        self.loss_type = loss_type.lower()

    def forward(self, interval_response: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if interval_response is None:
            return labels.new_tensor(0.0, dtype=torch.float32)
        labels = labels.long()
        target = self.class_targets[labels]
        resp = interval_response / interval_response.sum(dim=1, keepdim=True).clamp_min(1e-6)
        if self.loss_type == "kl":
            return F.kl_div(resp.clamp_min(1e-6).log(), target, reduction="batchmean")
        return F.smooth_l1_loss(resp, target)
