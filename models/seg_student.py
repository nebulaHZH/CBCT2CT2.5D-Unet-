#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seg_student.py — 从 TotalSegmentator 蒸馏出的 2D 学生分割网络。

用途
----
AFP（Anatomical Feature-Prioritized）损失需要在训练每一步提取"解剖特征"，
但 TotalSegmentator 是 3D nnU-Net，单例 112 秒，无法放进训练循环。

标准做法（KoalAI，SynthRAD2025 第 2 名）是先蒸馏一个轻量学生网络，
再用学生网络的中间层特征计算 AFP 损失：

    L_AFP = || φ_student(sCT) − φ_student(CT) ||₁

学生网络在全分辨率 2D 切片上运行，单次约 10 毫秒，可以每步都算。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.n1 = nn.GroupNorm(min(32, cout), cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.n2 = nn.GroupNorm(min(32, cout), cout)

    def forward(self, x):
        x = F.silu(self.n1(self.c1(x)))
        return F.silu(self.n2(self.c2(x)))


class SegStudent(nn.Module):
    """小型 U-Net 分割器；forward(return_features=True) 返回 (logits, 多尺度特征)。"""

    def __init__(self, in_channels: int = 1, n_classes: int = 8,
                 base: int = 32):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8]
        self.enc1 = _Block(in_channels, ch[0])
        self.enc2 = _Block(ch[0], ch[1])
        self.enc3 = _Block(ch[1], ch[2])
        self.enc4 = _Block(ch[2], ch[3])
        self.dec3 = _Block(ch[3] + ch[2], ch[2])
        self.dec2 = _Block(ch[2] + ch[1], ch[1])
        self.dec1 = _Block(ch[1] + ch[0], ch[0])
        self.head = nn.Conv2d(ch[0], n_classes, 1)
        self.n_classes = n_classes

    def forward(self, x, return_features: bool = False):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="bilinear",
                                                align_corners=False), e3], 1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear",
                                                align_corners=False), e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear",
                                                align_corners=False), e1], 1))
        logits = self.head(d1)
        if return_features:
            # AFP 需要"器官级"语义，所以取编码器的深层特征：
            #   e4 瓶颈（1/8，256 通道）= 器官身份
            #   e3（1/4，128 通道）= 器官各部分
            #   d3 解码器深层（1/4，128 通道）= 器官边界与上下文
            # 刻意不用 d1/d2：它们接近像素，和 L1 主损失重复，反而稀释 AFP 的作用。
            return logits, [e4, e3, d3]
        return logits


def afp_loss(pred_feats: list[torch.Tensor], gt_feats: list[torch.Tensor],
             weights: tuple[float, ...] = (0.5, 1.0, 1.0)) -> torch.Tensor:
    """解剖特征 L1：在冻结学生网络的特征空间对齐预测与 GT。"""
    loss = pred_feats[0].new_zeros(())
    wsum = 0.0
    for w, a, b in zip(weights, pred_feats, gt_feats):
        loss = loss + w * F.l1_loss(a, b.detach())
        wsum += w
    return loss / max(wsum, 1e-6)
