#!/usr/bin/env python3
"""compositional.py — 成分分解式 CBCT→CT 合成。

动机
----
逐体素 L1 回归在**组织交界处**会平均出非物理的中间值（骨/软组织之间、
脂肪/软组织之间），而 CBCT 在低密度区（脂肪 vs 软组织）对比度最差。
实测（SynthRAD2025 AB）：软组织 MAE 已降到 ~45 HU，但"脂肪/低密度"一档
仍有 ~125 HU、贡献了 43% 的总误差。

做法
----
不让网络直接回归 HU，而是预测**组织成分分数** + 一个小残差，由物理锚点合成：

    sCT(x) = Σ_k c_k(x) · μ_k + r(x),   k ∈ {air, fat, soft, bone}
    c = softmax(logits),  Σ c_k = 1
    μ_k 为可学习标量，初始化为物理 HU 值

这样：
  * 输出被约束在"组织混合"的物理意义上，不会在交界处产生 300~600 HU 的中间值
  * 部分容积由 c_k 直接表达（一个体素 70% 骨 + 30% 软组织是合法状态）
  * 4 张成分图可直接可视化，是论文里的解释性材料

辅助监督
--------
用 GT 的 HU 阈值生成伪标签，对 c 加交叉熵（air<-800 / fat -800..-50 /
soft -50..200 / bone>200），让成分图有明确语义，而不只是隐变量。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import UNet

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN

# 物理 HU 锚点 → [0,1] 归一化域
_ANCHOR_HU = (-1000.0, -90.0, 40.0, 650.0)      # air / fat / soft / bone
CLASS_THRESHOLDS = (-800.0, -50.0, 200.0)       # 伪标签分界（HU）


def hu_to01(hu: float) -> float:
    return (hu - HU_MIN) / HU_RANGE


class CompositionalUNet(nn.Module):
    """UNet 主干 + 成分分解头。

    主干输出 5 通道：前 4 通道是组织 logits，第 5 通道是残差。
    """

    N_CLASSES = 4

    def __init__(self, in_channels: int = 5, base_ch: int = 64,
                 num_res_units: int = 2, residual_scale: float = 0.15,
                 backbone: str = "unet"):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "mednext":
            from monai.networks.nets import MedNeXt
            self.backbone = MedNeXt(
                spatial_dims=2, in_channels=in_channels,
                out_channels=self.N_CLASSES + 1,
                init_filters=base_ch,
                blocks_down=(2, 2, 2, 2), blocks_bottleneck=2, blocks_up=(2, 2, 2, 2),
                kernel_size=7, norm_type="group", global_resp_norm=True,
            )
        elif backbone == "attn":
            from monai.networks.nets import AttentionUnet
            self.backbone = AttentionUnet(
                spatial_dims=2, in_channels=in_channels,
                out_channels=self.N_CLASSES + 1,
                channels=(base_ch, base_ch * 2, base_ch * 4, base_ch * 8),
                strides=(2, 2, 2),
            )
        else:
            self.backbone = UNet(
                spatial_dims=2, in_channels=in_channels,
                out_channels=self.N_CLASSES + 1,
                channels=(base_ch, base_ch * 2, base_ch * 4, base_ch * 8),
                strides=(2, 2, 2), num_res_units=num_res_units,
            )
        self.mu = nn.Parameter(torch.tensor([hu_to01(h) for h in _ANCHOR_HU]))
        self.residual_scale = residual_scale

    def forward(self, x: torch.Tensor, return_parts: bool = False):
        out = self.backbone(x)
        logits = out[:, : self.N_CLASSES]
        residual = torch.tanh(out[:, self.N_CLASSES:self.N_CLASSES + 1]) * self.residual_scale

        c = torch.softmax(logits, dim=1)                       # (B,4,H,W)
        mu = self.mu.view(1, -1, 1, 1)
        sct = (c * mu).sum(1, keepdim=True) + residual         # (B,1,H,W)
        sct = torch.clamp(sct, 0.0, 1.0)

        if return_parts:
            return sct, logits, c
        return sct


class CompositionalTimmUNet(CompositionalUNet):
    """成分分解头 + ImageNet 预训练编码器。

    与 CompositionalUNet 唯一的区别是主干：用 models.enc_unet.TimmUNet 输出
    N_CLASSES+1 通道（4 个组织 logits + 1 个残差），其余（softmax、物理锚点、
    CE 监督、clamp）完全复用父类。
    """

    def __init__(self, in_channels: int = 5, encoder: str = "resnet34",
                 residual_scale: float = 0.15, pretrained: bool = True,
                 edge_head: bool = False):
        nn.Module.__init__(self)
        from models.enc_unet import TimmUNet
        self.backbone_name = encoder
        self.edge_head = edge_head
        self.last_edge = None
        self.backbone = TimmUNet(in_channels=in_channels,
                                 out_channels=self.N_CLASSES + 1,
                                 backbone=encoder, pretrained=pretrained,
                                 edge_head=edge_head)
        self.mu = nn.Parameter(torch.tensor([hu_to01(h) for h in _ANCHOR_HU]))
        self.residual_scale = residual_scale

    def forward(self, x, return_parts: bool = False):
        if self.edge_head:
            out, edge = self.backbone(x)
            self.last_edge = edge
        else:
            out = self.backbone(x)
            self.last_edge = None
        logits = out[:, : self.N_CLASSES]
        residual = torch.tanh(out[:, self.N_CLASSES:self.N_CLASSES + 1]) * self.residual_scale
        c = torch.softmax(logits, dim=1)
        mu = self.mu.view(1, -1, 1, 1)
        sct = (c * mu).sum(1, keepdim=True) + residual
        sct = torch.clamp(sct, 0.0, 1.0)
        if return_parts:
            return sct, logits, c
        return sct


class CompositionalHRNetUNet(CompositionalUNet):
    """成分分解头 + HRNet 编码器（可选边界门控）。

    HRNet 全程并行维持多分辨率分支并在每个 stage 融合，深层特征仍保留高分辨率细节，
    用来替代 ResNet 的 stride 下采样（后者会把脂肪/软组织这种弱对比界面抹平）。

    edge_head=True 时，主干额外输出一张全分辨率的边界 logits，并据此对特征做门控：
    实测 46.8% 的误差集中在 1 体素宽的界面壳层（MAE 98 HU），门控把容量压到那里。
    """

    def __init__(self, in_channels: int = 5, encoder: str = "hrnet_w32",
                 residual_scale: float = 0.15, pretrained: bool = True,
                 edge_head: bool = False):
        nn.Module.__init__(self)
        from models.hrnet_unet import HRNetUNet
        self.backbone_name = encoder
        self.edge_head = edge_head
        self.backbone = HRNetUNet(in_channels=in_channels,
                                  out_channels=self.N_CLASSES + 1,
                                  backbone=encoder, pretrained=pretrained,
                                  edge_head=edge_head)
        self.mu = nn.Parameter(torch.tensor([hu_to01(h) for h in _ANCHOR_HU]))
        self.residual_scale = residual_scale
        self.last_edge = None

    def forward(self, x, return_parts: bool = False):
        if self.edge_head:
            out, edge = self.backbone(x)
            self.last_edge = edge
        else:
            out = self.backbone(x)
            self.last_edge = None
        logits = out[:, : self.N_CLASSES]
        residual = torch.tanh(out[:, self.N_CLASSES:self.N_CLASSES + 1]) * self.residual_scale
        c = torch.softmax(logits, dim=1)
        mu = self.mu.view(1, -1, 1, 1)
        sct = (c * mu).sum(1, keepdim=True) + residual
        sct = torch.clamp(sct, 0.0, 1.0)
        if return_parts:
            return sct, logits, c
        return sct


class CompositionalUNetPP(CompositionalUNet):
    """成分分解头 + U-Net++ 嵌套密集跳连解码器。

    我们的简单解码器只有 1.7 M 参数，而 46.8% 的误差集中在 1 体素界面壳层；
    U-Net++ 的密集重采样融合是 2.5D 里对细节保持最有效的结构。
    """

    def __init__(self, in_channels: int = 5, encoder: str = "resnet34",
                 residual_scale: float = 0.15, pretrained: bool = False,
                 deep_sup: bool = False):
        nn.Module.__init__(self)
        from models.unetpp import UNetPP
        self.backbone_name = encoder
        self.deep_sup = deep_sup
        self.last_aux = None
        self.backbone = UNetPP(in_channels=in_channels,
                               out_channels=self.N_CLASSES + 1,
                               backbone=encoder, pretrained=pretrained,
                               deep_sup=deep_sup)
        self.mu = nn.Parameter(torch.tensor([hu_to01(h) for h in _ANCHOR_HU]))
        self.residual_scale = residual_scale

    def _compose(self, out):
        logits = out[:, : self.N_CLASSES]
        residual = torch.tanh(out[:, self.N_CLASSES:self.N_CLASSES + 1]) * self.residual_scale
        c = torch.softmax(logits, dim=1)
        mu = self.mu.view(1, -1, 1, 1)
        return torch.clamp((c * mu).sum(1, keepdim=True) + residual, 0.0, 1.0), logits, c

    def forward(self, x, return_parts: bool = False):
        if self.deep_sup:
            out, aux = self.backbone(x)
            self.last_aux = [self._compose(a)[0] for a in aux]
        else:
            out = self.backbone(x)
            self.last_aux = None
        sct, logits, c = self._compose(out)
        if return_parts:
            return sct, logits, c
        return sct


def pseudo_class(gt01: torch.Tensor) -> torch.Tensor:
    """由 GT（[0,1] 域）生成组织伪标签 (B,H,W)，取值 0..3。"""
    hu = gt01 * HU_RANGE + HU_MIN
    t = torch.tensor(CLASS_THRESHOLDS, device=hu.device)
    cls = torch.zeros_like(hu[:, 0], dtype=torch.long)
    cls = cls + (hu[:, 0] > t[0]).long() + (hu[:, 0] > t[1]).long() + (hu[:, 0] > t[2]).long()
    return cls


def composition_ce(logits: torch.Tensor, gt01: torch.Tensor,
                   mask: torch.Tensor) -> torch.Tensor:
    """体内成分交叉熵（伪标签监督）。"""
    target = pseudo_class(gt01)                                  # (B,H,W)
    ce = F.cross_entropy(logits, target, reduction="none")       # (B,H,W)
    w = mask[:, 0]
    return (ce * w).sum() / w.sum().clamp(min=1.0)
