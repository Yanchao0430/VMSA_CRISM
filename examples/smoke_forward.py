from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from crism_unified.models.vmsa_wrapper import VMSAParams, VMSAWrapper


def main() -> None:
    cfg = yaml.safe_load((Path(__file__).with_name("smoke_config.yaml")).read_text())
    m = cfg["model"]
    params = VMSAParams(
        model_type=m["model_type"],
        embed_dim=int(m["embed_dim"]),
        d_state=int(m["d_state"]),
        ssm_ratio=float(m["ssm_ratio"]),
        depth=int(m["depth"]),
        drop_path_rate=float(m["drop_path_rate"]),
        num_classes=int(m["num_classes"]),
        conv3d_channel=int(m["conv3d_channel"]),
        conv3d_kernel_1=tuple(m["conv3d_kernel_1"]),
        conv3d_kernel_2=tuple(m["conv3d_kernel_2"]),
        conv3d_kernel_3=tuple(m["conv3d_kernel_3"]),
        dim_patch=int(m["dim_patch"]),
        use_sam=True,
    )
    model = VMSAWrapper(params).cpu().eval()
    x = torch.randn(2, 1, int(m["dim_patch"]), 15, 15)
    with torch.no_grad():
        logits = model(x)
    print("logits shape:", tuple(logits.shape))
    assert tuple(logits.shape) == (2, int(m["num_classes"]))
    print("VMSA smoke test passed.")


if __name__ == "__main__":
    main()
