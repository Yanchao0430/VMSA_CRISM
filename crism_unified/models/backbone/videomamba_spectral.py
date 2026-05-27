# models/videomamba_spectral.py

"""
VisionMamba with Spectral Attention for CRISM Classification
修复版：正确的导入路径
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from torch import Tensor
from typing import Optional
from einops import rearrange, repeat
import math

#  正确的导入路径
from .csms6s import SelectiveScanMamba

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


# ============================================================================
# 从原始 videomamba.py 复制基础类（保持100%兼容）
# ============================================================================

class mamba_init:
    """Mamba初始化方法（从原始文件复制）"""

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 0:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 0:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D


class Residual(nn.Module):
    """残差连接"""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class LayerNormalize(nn.Module):
    """层归一化 + 函数"""

    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class MLP_Block(nn.Module):
    """前馈网络"""

    def __init__(self, in_features, hidden_features, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0. else nn.Identity(),
            nn.Linear(hidden_features, in_features)
        )

    def forward(self, x):
        return self.mlp(x)


class Block(nn.Module, mamba_init):
    """Mamba Block（从原始文件复制）"""

    def __init__(self,
                 scan_type=None,
                 group_type=None,
                 k_group=None,
                 dim=None,
                 dt_rank="auto",
                 d_state=None,
                 d_model=None,
                 ssm_ratio=None,
                 bimamba=None,
                 seq=False,
                 force_fp32=True,
                 dropout=0.0,
                 **kwargs):
        super().__init__()
        act_layer = nn.SiLU
        dt_min = 0.001
        dt_max = 0.1
        dt_init = "random"
        dt_scale = 1.0
        dt_init_floor = 1e-4
        bias = False
        self.force_fp32 = force_fp32
        self.seq = seq
        self.k_group = k_group
        self.group_type = group_type
        self.scan_type = scan_type
        d_inner = int(ssm_ratio * d_model)
        dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank

        # in proj
        self.in_proj = nn.Linear(dim, d_inner * 2, bias=bias, **kwargs)
        self.act: nn.Module = act_layer()
        self.forward_conv1d = nn.Conv1d(
            in_channels=d_inner, out_channels=d_inner, kernel_size=1
        )
        self.conv2d = nn.Conv2d(
            in_channels=d_inner, out_channels=d_inner, groups=d_inner,
            bias=True, kernel_size=(1, 1), **kwargs,
        )
        self.conv3d = nn.Conv3d(
            in_channels=d_inner, out_channels=d_inner, groups=d_inner,
            bias=True, kernel_size=(1, 1, 1), **kwargs,
        )

        # x proj
        self.x_proj = [
            nn.Linear(d_inner, (dt_rank + d_state * 2), bias=False, **kwargs)
            for _ in range(k_group)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj

        # dt proj
        self.dt_projs = [
            self.dt_init(dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **kwargs)
            for _ in range(k_group)
        ]
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        # A, D
        self.A_logs = self.A_log_init(d_state, d_inner, copies=k_group, merge=True)
        self.Ds = self.D_init(d_inner, copies=k_group, merge=True)

        # out proj
        self.out_norm = nn.LayerNorm(d_inner)
        self.out_proj = nn.Linear(d_inner, dim, bias=bias, **kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

    def scan(self, x, scan_type=None, group_type=None, route=None):
        if group_type == 'Patch':
            x_hwwh = torch.stack(
                [x.view(self.B, -1, self.L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(self.B, -1, self.L)],
                dim=1).view(self.B, 2, -1, self.L)
            xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)
        elif group_type == 'Linear':
            xs = torch.stack([x, torch.flip(x, dims=[-1])], dim=1)
        return xs

    def forward(self, x: Tensor, route=None, SelectiveScan=SelectiveScanMamba):
        x = self.in_proj(x)
        x, z = x.chunk(2, dim=-1)
        z = self.act(z)

        # forward conv1d
        if self.group_type == 'Linear':
            x1_rearranged = rearrange(x, "b s d -> b d s").contiguous()
            x = self.forward_conv1d(x1_rearranged)
            x = self.act(x)

        def selective_scan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True, nrows=1):
            return SelectiveScan.apply(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows, False)

        if len(x.size()) == 3:
            B, D, L = x.shape
        self.B = B
        self.L = L
        D, N = self.A_logs.shape
        K, D, R = self.dt_projs_weight.shape

        # scan
        xs = self.scan(x, scan_type=self.scan_type, group_type=self.group_type, route=route)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)

        xs = xs.view(B, -1, L)
        dts = dts.contiguous().view(B, -1, L)
        Bs = Bs.contiguous()
        Cs = Cs.contiguous()

        As = -torch.exp(self.A_logs.float())
        Ds = self.Ds.float()
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        to_fp32 = lambda *args: (_a.to(torch.float32) for _a in args)

        if self.force_fp32:
            xs, dts, Bs, Cs = to_fp32(xs, dts, Bs, Cs)

        if self.seq:
            out_y = []
            for i in range(self.k_group):
                yi = selective_scan(
                    xs.view(B, K, -1, L)[:, i], dts.view(B, K, -1, L)[:, i],
                    As.view(K, -1, N)[i], Bs[:, i].unsqueeze(1), Cs[:, i].unsqueeze(1), Ds.view(K, -1)[i],
                    delta_bias=dt_projs_bias.view(K, -1)[i],
                    delta_softplus=True,
                ).view(B, -1, L)
                out_y.append(yi)
            out_y = torch.stack(out_y, dim=1)
        else:
            out_y = selective_scan(
                xs, dts,
                As, Bs, Cs, Ds,
                delta_bias=dt_projs_bias,
                delta_softplus=True,
            ).view(B, K, -1, L)

        assert out_y.dtype == torch.float

        if out_y.size(1) == 2:
            y = out_y[:, 0] + torch.flip(out_y[:, 1], dims=[-1])
            y = y.transpose(dim0=1, dim1=2).contiguous()
            y = self.out_norm(y)

        y = y * z
        out = self.dropout(self.out_proj(y))

        return out


# ============================================================================
#  核心改进：光谱注意力模块（替代3个独立Transformer）
# ============================================================================

class SpectralAttentionBlock(nn.Module):
    """
    光谱注意力块 - 专门建模CRISM波段间的关系

    核心优势：
    1. 用1个统一模块替代3个独立Transformer
    2. 建模全局波段依赖（不分patch）
    3. 添加通道注意力学习重要波段
    4. 更轻量，避免过拟合
    """

    def __init__(self, embed_dim=32, num_heads=4, dropout=0.1):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # 1. 多头自注意力（建模光谱维度依赖）
        self.mha = nn.MultiheadAttention(
            embed_dim, num_heads,
            dropout=dropout,
            batch_first=True
        )

        # 2. 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )

        # 3. 层归一化
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # 4. 通道注意力（学习重要波段特征）
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(embed_dim, embed_dim // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(embed_dim // 4, embed_dim, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x, mask=None):
        """
        Args:
            x: (B, L, C) - B=batch, L=序列长度(251), C=embed_dim(32)
            mask: 可选的注意力mask
        Returns:
            out: (B, L, C)
        """
        # 1. 多头自注意力 + 残差连接
        x_norm = self.norm1(x)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm, attn_mask=mask)
        x = x + attn_out

        # 2. 前馈网络 + 残差连接
        x = x + self.ffn(self.norm2(x))

        # 3. 通道注意力增强
        x_t = x.transpose(1, 2)  # (B, C, L)
        gate = self.channel_attention(x_t)  # (B, C, 1)
        x_t = x_t * gate  # 加权重要特征
        x = x_t.transpose(1, 2)  # (B, L, C)

        return x


# ============================================================================
#  新模型：VisionMamba with Spectral Attention
# ============================================================================

class VisionMamba(nn.Module):
    """
    VisionMamba with Spectral Attention

     核心改进：
    - 用1个统一的光谱注意力模块替代原来的3个独立Transformer
    - 在拼接后的特征上整体处理，建模全局波段依赖
    - 保持与原始模型100%兼容的接口和训练流程

     修复：
    - 动态计算embedding层的输入维度，自动适配3D卷积输出
    """

    def __init__(
            self,
            model_type=None,
            k_group=None,
            depth=None,
            embed_dim=None,
            d_state: int = None,
            ssm_ratio: int = None,
            num_classes: int = None,
            drop_rate=0.,
            drop_path_rate=0.1,
            fused_add_norm=False,
            residual_in_fp32=True,
            bimamba=True,
            fc_drop_rate=0.,
            use_checkpoint=False,
            checkpoint_num=0,
            Pos_Cls=False,
            pos: str = None,
            cls: str = None,
            conv3D_channel: int = None,
            conv3D_kernel_1: int = None,
            conv3D_kernel_2: int = None,
            conv3D_kernel_3: int = None,
            dim_patch: int = None,
            dim_linear_1: int = None,
            dim_linear_2: int = None,
            dim_linear_3: int = None,
            **kwargs,
    ):
        super().__init__()

        print("\n" + "=" * 70)
        print("Using Spectral Attention VisionMamba")
        print("=" * 70)
        print(f"  Architecture: {model_type}")
        print(f"  Embedding dimension: {embed_dim}")
        print(f"  Depth: {depth}")
        print(f"  Number of classes: {num_classes}")

        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.use_checkpoint = use_checkpoint
        self.checkpoint_num = checkpoint_num
        self.Pos_Cls = Pos_Cls
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.k_group = k_group if k_group is not None else 2
        self.depth = depth
        self.model_type = model_type

        # ===== 1. 3D卷积特征提取（完全保持原样）=====
        self.conv3d_features_1 = nn.Sequential(
            nn.Conv3d(1, out_channels=conv3D_channel, kernel_size=conv3D_kernel_1),
            nn.BatchNorm3d(conv3D_channel),
            nn.ReLU(),
        )
        self.conv3d_features_2 = nn.Sequential(
            nn.Conv3d(1, out_channels=conv3D_channel, kernel_size=conv3D_kernel_2),
            nn.BatchNorm3d(conv3D_channel),
            nn.ReLU(),
        )
        self.conv3d_features_3 = nn.Sequential(
            nn.Conv3d(1, out_channels=conv3D_channel, kernel_size=conv3D_kernel_3),
            nn.BatchNorm3d(conv3D_channel),
            nn.ReLU(),
        )

        #  计算实际的特征维度（通过测试输入自动推断）
        with torch.no_grad():
            dummy_input = torch.randn(1, 1, dim_patch, 15, 15)

            # 计算conv3d输出尺寸
            x1_test = self.conv3d_features_1(dummy_input)
            x2_test = self.conv3d_features_2(dummy_input)
            x3_test = self.conv3d_features_3(dummy_input)

            # scan后的维度
            _, C1, T1, H1, W1 = x1_test.shape
            _, C2, T2, H2, W2 = x2_test.shape
            _, C3, T3, H3, W3 = x3_test.shape

            # scan操作后: (B, C, T, H, W) -> (B, H, W, C*T)
            feat_dim_1 = C1 * T1  # 32 * 26 = 832
            feat_dim_2 = C2 * T2  # 32 * 24 = 768
            feat_dim_3 = C3 * T3  # 32 * 22 = 704

            print("  Inferred feature dimensions:")
            print(f"    Conv3D-1 output: {list(x1_test.shape)} -> embedding input: {feat_dim_1}")
            print(f"    Conv3D-2 output: {list(x2_test.shape)} -> embedding input: {feat_dim_2}")
            print(f"    Conv3D-3 output: {list(x3_test.shape)} -> embedding input: {feat_dim_3}")

        # ===== 2.  空间Embedding（使用动态计算的维度）=====
        self.embedding_spatial_1 = nn.Sequential(nn.Linear(feat_dim_1, embed_dim))
        self.embedding_spatial_2 = nn.Sequential(nn.Linear(feat_dim_2, embed_dim))
        self.embedding_spatial_3 = nn.Sequential(nn.Linear(feat_dim_3, embed_dim))

        # ===== 3. 归一化和池化（完全保持原样）=====
        self.norm = nn.LayerNorm(embed_dim)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten(1)

        # ===== 4. 位置编码等（保持原样）=====
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1792 + 1, self.embed_dim))
        self.temporal_pos_embedding = nn.Parameter(torch.zeros(1, 28, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        # ===== 5. DropPath =====
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        inter_dpr = [0.0] + dpr
        self.drop_path = nn.Dropout(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # ===== 6.  新：光谱注意力模块（替代3个独立Transformer）=====
        print(f"  Initializing {depth} spectral attention blocks...")
        print("    Replaces the original independent transformer branches.")
        print("    Models spectral dependencies across all patch tokens.")
        print("    Uses a compact parameterization.")

        self.spectral_blocks = nn.ModuleList([
            SpectralAttentionBlock(
                embed_dim=embed_dim,
                num_heads=4,
                dropout=drop_path_rate
            )
            for i in range(depth)
        ])

        # ===== 7. FFN（完全保持原样）=====
        self.FFN = nn.ModuleList([
            Residual(
                LayerNormalize(
                    embed_dim, MLP_Block(embed_dim, embed_dim, dropout=drop_path_rate)
                )
            )
            for i in range(depth)
        ])

        # ===== 8. Mamba层（完全保持原样）=====
        print(f"  Initializing {depth} Mamba blocks...")

        self.layers = nn.ModuleList([
            Block(
                group_type='Linear',
                k_group=2,
                dim=embed_dim,
                d_state=d_state,
                d_model=embed_dim,
                ssm_ratio=ssm_ratio,
                bimamba=bimamba,
                **kwargs,
            )
            for i in range(depth)
        ])

        # ===== 9. 分类头（完全保持原样）=====
        self.head_drop = nn.Dropout(fc_drop_rate) if fc_drop_rate > 0 else nn.Identity()
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        print("Model initialization complete.")
        print("=" * 70 + "\n")

    def get_num_layers(self):
        return len(self.layers)

    def scan(self, x, scan_type=None, group_type=None):
        """扫描操作（完全保持原样）"""
        x = rearrange(x, 'b c t h w -> b (c t) h w')
        x = rearrange(x, 'b c h w -> b h w c')
        return x

    def forward_features(self, x, inference_params=None):
        """
        特征提取 - 完全保持原样，只改Transformer部分

        Args:
            x: (B, 1, 30, 15, 15) - CRISM数据
        Returns:
            feature: (B, embed_dim) - 特征向量
        """
        # ===== 1. 3D卷积特征提取 =====
        x_1 = self.conv3d_features_1(x)
        x_2 = self.conv3d_features_2(x)
        x_3 = self.conv3d_features_3(x)

        # ===== 2. Scan操作 =====
        x_1 = self.scan(x_1)
        x_2 = self.scan(x_2)
        x_3 = self.scan(x_3)

        # ===== 3. 空间Embedding =====
        x_1 = self.embedding_spatial_1(x_1)
        x_2 = self.embedding_spatial_2(x_2)
        x_3 = self.embedding_spatial_3(x_3)

        x_1 = self.pos_drop(x_1)
        x_2 = self.pos_drop(x_2)
        x_3 = self.pos_drop(x_3)

        # ===== 4. Flatten并拼接 =====
        LG_1 = rearrange(x_1, 'b h w c-> b (h w) c')
        LG_2 = rearrange(x_2, 'b h w c-> b (h w) c')
        LG_3 = rearrange(x_3, 'b h w c-> b (h w) c')
        LG = torch.cat([LG_1, LG_2, LG_3], dim=1)

        # ===== 5.  光谱注意力 + Mamba（核心改进）=====
        if self.model_type == 'Parallel MT':
            # 并行模式：光谱注意力 || Mamba
            for i in range(self.depth):
                # 光谱注意力分支（整体处理，不分patch）
                LG_spec = self.spectral_blocks[i](LG)
                LG_spec = self.FFN[i](LG_spec)

                # Mamba分支
                LG_mamba = LG + self.drop_path(self.layers[i](self.norm(LG)))

                # 融合两个分支
                LG = LG_spec + LG_mamba

        elif self.model_type == 'Interval MT':
            # 交替模式：光谱注意力 -> Mamba -> 光谱注意力 -> ...
            for i in range(self.depth):
                LG = self.spectral_blocks[i](LG)
                LG = self.FFN[i](LG)
                LG = LG + self.drop_path(self.layers[i](self.norm(LG)))

        elif self.model_type == 'Series TM':
            # 串行模式：先光谱注意力，后Mamba
            for i in range(self.depth):
                LG = self.spectral_blocks[i](LG)
                LG = self.FFN[i](LG)

            for i in range(self.depth):
                LG = LG + self.drop_path(self.layers[i](self.norm(LG)))

        elif self.model_type == 'Series MT':
            # 串行模式：先Mamba，后光谱注意力
            for i in range(self.depth):
                LG = LG + self.drop_path(self.layers[i](self.norm(LG)))

            for i in range(self.depth):
                LG = self.spectral_blocks[i](LG)
                LG = self.FFN[i](LG)

        # ===== 6. 全局平均池化 =====
        feature = LG.mean(dim=1)  # [B, 32]

        return feature

    def forward(self, x, inference_params=None):
        """
        完整前向传播 - 完全兼容原始接口

        Args:
            x: (B, 1, 30, 15, 15) - CRISM数据
        Returns:
            logits: (B, num_classes) - 分类logits
            feature: (B, embed_dim) - 特征向量
        """
        feature = self.forward_features(x, inference_params)
        x = self.head(self.head_drop(feature))
        return x, feature


