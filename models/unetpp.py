#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""unetpp.py — U-Net++（嵌套密集跳连）解码器 + 预训练编码器。

动机
----
我们的简单解码器只有 1.7 M 参数，而 46.8% 的误差集中在 1 体素宽的界面壳层
（MAE 98 HU）。U-Net++ 用嵌套密集跳连让每一层的特征反复重采样后再融合，
是文献里对细节保持最有效的 2.5D 结构（SynthRAD2025 第 3 名即用此结构）。

结构
----
X[i][0] = 编码器第 i 级特征（经 1x1 投影到 dch[i]）
X[i][j] = conv( concat(X[i][0..j-1], up(X[i+1][j-1])) )     j >= 1
输出     = conv( concat(X[0][0..4]) ) → 上采样到输入分辨率

编解码通道按 dch = (64, 96, 128, 256, 512) 配置，全分辨率由最后的上采样补足。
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


class UNetPP(nn.Module):
    def __init__(self, in_channels: int = 5, out_channels: int = 5,
                 backbone: str = "resnet34",
                 dch: tuple[int, ...] = (64, 96, 128, 256, 512),
                 pretrained: bool = False, deep_sup: bool = False):
        super().__init__()
        enc = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                out_indices=(0, 1, 2, 3, 4))
        _replace_first_conv(enc, in_channels)
        _bn_to_gn(enc)
        self.encoder = enc
        self.backbone_name = backbone

        chs = list(enc.feature_info.channels())        # 5 级
        self.N = min(len(chs), len(dch))
        chs = chs[: self.N]
        self.dch = list(dch[: self.N])

        # 编码器特征 → 统一通道
        self.proj = nn.ModuleList([nn.Conv2d(chs[i], self.dch[i], 1) for i in range(self.N)])

        # 嵌套节点 X[i][j]，j>=1
        self.blocks = nn.ModuleDict()
        for j in range(1, self.N):
            for i in range(0, self.N - j):
                cin = sum(self.dch[i] for _ in range(j)) + self.dch[i + 1]
                self.blocks[f"{i}_{j}"] = _ConvBlock(cin, self.dch[i])

        # 输出头：聚合 X[0][0..N-1]
        self.head = nn.Conv2d(sum(self.dch[0] for _ in range(self.N)), out_channels, 1)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            if self.head.bias is not None:
                self.head.bias.fill_(0.3)

        # 深监督头：每个 X[0][j] 单独预测一份，训练时加权求和
        self.deep_sup = deep_sup
        if deep_sup:
            self.aux_heads = nn.ModuleList(
                [nn.Conv2d(self.dch[0], out_channels, 1) for _ in range(self.N)])
            with torch.no_grad():
                for h in self.aux_heads:
                    h.weight.mul_(0.1)
                    if h.bias is not None:
                        h.bias.fill_(0.3)

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        feats = self.encoder(x)[: self.N]
        X = {}
        for i in range(self.N):
            X[(i, 0)] = self.proj[i](feats[i])

        for j in range(1, self.N):
            for i in range(0, self.N - j):
                parts = [X[(i, k)] for k in range(j)]
                up = F.interpolate(X[(i + 1, j - 1)], size=X[(i, 0)].shape[-2:],
                                   mode="bilinear", align_corners=False)
                parts.append(up)
                X[(i, j)] = self.blocks[f"{i}_{j}"](torch.cat(parts, dim=1))

        out = torch.cat([X[(0, j)] for j in range(self.N)], dim=1)
        out = self.head(out)
        out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)

        if not self.deep_sup:
            return out
        aux = [F.interpolate(self.aux_heads[j](X[(0, j)]), size=(H, W),
                             mode="bilinear", align_corners=False)
               for j in range(self.N)]
        return out, aux
