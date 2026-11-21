#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hrnet_unet.py — 用 HRNet 替换 ResNet 编码器。

动机
----
脂肪（≈ −100 HU）与软组织（≈ +40 HU）只差 140 HU，归一化后占动态范围（4095）的 3.4%，
而 CBCT 噪声约 ±40 HU。ResNet 的 stride 下采样对这种弱梯度是破坏性的：界面信息在浅层
就被平均掉，解码器无从恢复 —— 实测 46.8% 的误差集中在 1 体素宽的界面壳层，MAE 98 HU。

HRNet 从头到尾并行维持多分辨率分支，并在每个 stage 反复融合：
最深层（1/16）拿到的不是抽象的 1/32 语义，而是保留了高分辨率细节的混合特征。

本实现把 HRNet 的 4 级特征 (1/2, 1/4, 1/8, 1/16) 接一个 U 型解码器，
最后上采样回输入分辨率，输出 4 个组织 logits + 1 个残差（与 CompositionalUNet 对齐）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from models.enc_unet import _bn_to_gn, _replace_first_conv


class _ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(32, cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(32, cout), cout)

    def forward(self, x):
        x = F.silu(self.norm1(self.conv1(x)))
        return F.silu(self.norm2(self.conv2(x)))


class HRNetUNet(nn.Module):
    """HRNet 特征金字塔 + U 型解码器。

    Args:
        backbone: timm 的 hrnet_* 名称（hrnet_w18 / hrnet_w32 / ...）
        out_channels: 5 = 4 组织 logits + 1 残差（与成分分解头一致）
        edge_head: True 时额外输出边界 logits（多尺度深监督），返回 (out, edge)
    """

    def __init__(self, in_channels: int = 5, out_channels: int = 5,
                 backbone: str = "hrnet_w32",
                 decoder_channels: tuple[int, ...] = (256, 128, 64, 32),
                 edge_head: bool = False, pretrained: bool = True):
        super().__init__()
        enc = timm.create_model(backbone, pretrained=pretrained,
                                features_only=True, out_indices=(0, 1, 2, 3))
        _replace_first_conv(enc, in_channels)
        _bn_to_gn(enc)
        self.encoder = enc
        self.backbone_name = backbone

        chs = list(enc.feature_info.channels())          # 64,128,256,512
        dch = list(decoder_channels[: len(chs)])
        self.ndec = len(chs)

        self.reduce = nn.Conv2d(chs[-1], dch[-1], 1)
        self.blocks = nn.ModuleList(
            [_ConvBlock(dch[i + 1] + chs[i], dch[i]) for i in range(self.ndec - 2, -1, -1)]
        )
        # 最后一级 1/2 分辨率 → 全分辨率，需要一个额外的细化块
        self.final = _ConvBlock(dch[0], dch[0] // 2)
        self.head = nn.Conv2d(dch[0] // 2, out_channels, 1)

        self.edge_head = edge_head
        self.edge_alpha = 0.5          # 门控强度：w = 1 + alpha*tanh(edge_logit)
        if edge_head:
            self.edge_out = nn.Conv2d(dch[0] // 2, 1, 1)

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        feats = self.encoder(x)[: self.ndec]             # 1/2,1/4,1/8,1/16

        h = self.reduce(feats[-1])
        for k, i in enumerate(range(self.ndec - 2, -1, -1)):
            h = F.interpolate(h, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            h = self.blocks[k](torch.cat([h, feats[i]], dim=1))

        # 1/2 → 全分辨率
        h = F.interpolate(h, size=(H, W), mode="bilinear", align_corners=False)
        h = self.final(h)

        if self.edge_head:
            edge = self.edge_out(h)                      # 边界 logits（全分辨率）
            # 边界门控：把容量按 w 重新分配到界面附近
            w = 1.0 + self.edge_alpha * torch.tanh(edge)
            out = self.head(h * w)
            return out, edge
        return self.head(h)


def build_hrnet_unet(cargs: dict, in_channels: int = 5) -> nn.Module:
    return HRNetUNet(
        in_channels=in_channels,
        out_channels=5,
        backbone=str(cargs.get("encoder", "hrnet_w32")),
        edge_head=bool(cargs.get("edge_head", False)),
    )
