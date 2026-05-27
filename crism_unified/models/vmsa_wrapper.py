
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class VMSAParams:
    model_type: str
    embed_dim: int
    d_state: int
    ssm_ratio: float
    depth: int
    drop_path_rate: float
    num_classes: int
    conv3d_channel: int
    conv3d_kernel_1: tuple
    conv3d_kernel_2: tuple
    conv3d_kernel_3: tuple
    dim_patch: int
    use_sam: bool = True


class VMSAWrapper(nn.Module):
    def __init__(self, params: VMSAParams):
        super().__init__()
        from .backbone.videomamba_spectral import VisionMamba
        self.backbone = VisionMamba(
            model_type=params.model_type,
            embed_dim=params.embed_dim,
            d_state=params.d_state,
            ssm_ratio=params.ssm_ratio,
            drop_path_rate=params.drop_path_rate,
            num_classes=params.num_classes,
            depth=params.depth,
            conv3D_channel=params.conv3d_channel,
            conv3D_kernel_1=params.conv3d_kernel_1,
            conv3D_kernel_2=params.conv3d_kernel_2,
            conv3D_kernel_3=params.conv3d_kernel_3,
            dim_patch=params.dim_patch,
        )

        # Ablation: w/o SAM
        if not bool(getattr(params, 'use_sam', True)):
            depth = len(self.backbone.spectral_blocks) if hasattr(self.backbone, 'spectral_blocks') else 0
            if hasattr(self.backbone, 'spectral_blocks'):
                self.backbone.spectral_blocks = nn.ModuleList([nn.Identity() for _ in range(depth)])
            if hasattr(self.backbone, 'FFN'):
                self.backbone.FFN = nn.ModuleList([nn.Identity() for _ in range(depth)])
            # Force a Mamba-only route in forward_features.
            self.backbone.model_type = 'Series MT'
            print('[Ablation] Spectral Attention disabled: spectral blocks and FFN are set to Identity.')

    def forward(self, x):
        logits, _ = self.backbone(x)
        return logits
