from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from crism_unified.models.vmsa_wrapper import VMSAWrapper
from crism_unified.models.band_gate import IntervalBandGate


class CRBranchEncoder(nn.Module):
    def __init__(self, in_bands: int, out_dim: int = 128, hidden: int = 8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(1, hidden, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden, hidden, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(hidden),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.proj = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x)
        z = self.pool(z).flatten(1)
        z = self.proj(z)
        return z


class PhysPriorVMSA(nn.Module):
    """
    Fast, minimally invasive wrapper:
    - existing VMSA backbone remains the main classifier
    - CR branch is lightweight and fused at feature/logit level
    - keeps output style (logits, feature)
    """

    def __init__(self, params, cr_bands: int, cr_hidden: int = 8, proto_dim: int = 128,
                 gate_group_size: int = 4, fusion_alpha: float = 0.25, aux_logit_scale: float = 0.15):
        super().__init__()
        self.backbone = VMSAWrapper(params)
        self.num_classes = int(params.num_classes)
        self.proto_dim = int(proto_dim)
        self.band_gate = IntervalBandGate(cr_bands, group_size=gate_group_size)
        self.cr_encoder = CRBranchEncoder(cr_bands, out_dim=self.proto_dim, hidden=cr_hidden)
        self.aux_classifier = nn.Linear(self.proto_dim, self.num_classes)
        self.feature_proj = nn.Linear(self.num_classes + self.proto_dim, self.proto_dim)
        self.fusion_alpha = float(fusion_alpha)
        self.aux_logit_scale = float(aux_logit_scale)

    def _run_backbone(self, x_main: torch.Tensor):
        out = self.backbone(x_main)
        if isinstance(out, tuple):
            logits = out[0]
            base_feat = out[1]
        else:
            logits = out
            base_feat = logits
        if base_feat.ndim > 2:
            base_feat = base_feat.flatten(1)
        return logits, base_feat

    def forward(self, x_main: torch.Tensor, x_cr: torch.Tensor | None = None):
        logits_main, base_feat = self._run_backbone(x_main)

        if x_cr is None:
            fused_feature = F.normalize(self.feature_proj(torch.cat([logits_main, logits_main], dim=1)), dim=1)
            return {
                "logits": logits_main,
                "feature": fused_feature,
                "gate_weights": None,
                "aux_logits": None,
            }

        x_cr_g = self.band_gate(x_cr)
        cr_feat = self.cr_encoder(x_cr_g)
        aux_logits = self.aux_classifier(cr_feat)
        logits = logits_main + self.aux_logit_scale * aux_logits
        joint_feat = torch.cat([base_feat, cr_feat], dim=1)
        feature = F.normalize(self.feature_proj(joint_feat), dim=1)
        return {
            "logits": logits,
            "feature": feature,
            "gate_weights": self.band_gate.band_weights().detach(),
            "aux_logits": aux_logits,
        }
