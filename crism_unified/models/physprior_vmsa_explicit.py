
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from crism_unified.models.vmsa_wrapper import VMSAWrapper
from crism_unified.models.diagnostic_band_gate import ClassConditionalDiagnosticIntervalGate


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


class ExplicitPhysPriorVMSA(nn.Module):
    """
    Ablation-aware VMSA.
    Supported flags:
      - use_dp_branch: disable the diagnostic-prior branch entirely.
      - use_prior_guided_fusion: keep DPB but remove its contribution to final prediction.
    """

    def __init__(
        self,
        params,
        cr_bands: int,
        interval_lengths,
        cr_hidden: int = 8,
        proto_dim: int = 128,
        fusion_alpha: float = 0.20,
        aux_logit_scale: float = 0.10,
        gate_sample_hidden: int = 32,
        use_dp_branch: bool = True,
        use_prior_guided_fusion: bool = True,
    ):
        super().__init__()
        self.backbone = VMSAWrapper(params)
        self.num_classes = int(params.num_classes)
        self.proto_dim = int(proto_dim)
        self.interval_lengths = [int(x) for x in interval_lengths]
        self.use_dp_branch = bool(use_dp_branch)
        self.use_prior_guided_fusion = bool(use_prior_guided_fusion)
        self.fusion_alpha = float(fusion_alpha)
        self.aux_logit_scale = float(aux_logit_scale)

        if self.use_dp_branch:
            self.band_gate = ClassConditionalDiagnosticIntervalGate(
                self.interval_lengths,
                num_classes=self.num_classes,
                sample_hidden=gate_sample_hidden,
            )
            self.cr_encoder = CRBranchEncoder(cr_bands, out_dim=self.proto_dim, hidden=cr_hidden)
            self.aux_classifier = nn.Linear(self.proto_dim, self.num_classes)
        else:
            self.band_gate = None
            self.cr_encoder = None
            self.aux_classifier = None

        self.feature_proj = nn.Linear(self.num_classes + self.proto_dim, self.proto_dim)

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

    def _interval_response(self, x_cr_g: torch.Tensor) -> torch.Tensor:
        responses = []
        start = 0
        for n in self.interval_lengths:
            seg = x_cr_g[:, :, start:start + n, :, :]
            resp = seg.abs().mean(dim=(1, 2, 3, 4))
            responses.append(resp)
            start += n
        return torch.stack(responses, dim=1)

    def _base_only_feature(self, base_feat: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros(base_feat.size(0), self.proto_dim, device=base_feat.device, dtype=base_feat.dtype)
        joint = torch.cat([base_feat, zeros], dim=1)
        return F.normalize(self.feature_proj(joint), dim=1)

    def forward(self, x_main: torch.Tensor, x_cr: torch.Tensor | None = None):
        logits_main, base_feat = self._run_backbone(x_main)

        if (not self.use_dp_branch) or (x_cr is None):
            return {
                "logits": logits_main,
                "feature": self._base_only_feature(base_feat),
                "gate_weights": None,
                "interval_weights": None,
                "interval_response": None,
                "aux_logits": None,
                "cr_feat": None,
                "class_interval_table": None,
            }

        x_cr_g = self.band_gate(x_cr, class_logits=logits_main)
        cr_feat = self.cr_encoder(x_cr_g)
        aux_logits = self.aux_classifier(cr_feat)
        interval_response = self._interval_response(x_cr_g)

        if self.use_prior_guided_fusion:
            logits = logits_main + self.aux_logit_scale * aux_logits
            joint_feat = torch.cat([base_feat, cr_feat], dim=1)
            feature = F.normalize(self.feature_proj(joint_feat), dim=1)
        else:
            logits = logits_main
            feature = self._base_only_feature(base_feat)

        return {
            "logits": logits,
            "feature": feature,
            "gate_weights": self.band_gate.band_weights().detach(),
            "interval_weights": self.band_gate.interval_weights().detach(),
            "interval_response": interval_response,
            "aux_logits": aux_logits,
            "cr_feat": cr_feat,
            "class_interval_table": self.band_gate.class_interval_table().detach(),
        }
