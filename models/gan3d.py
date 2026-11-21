#!/usr/bin/env python3
"""gan3d.py — 3D PatchGAN 判别器（3D GAN 训练用）。

输入 (B,1,Z,H,W)，输出低分辨率真伪图。配合 train3d.py 的 --adv_weight。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PatchDiscriminator3D(nn.Module):
    def __init__(self, in_channels: int = 1, base: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, base, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv3d(base, base * 2, 4, 2, 1), nn.BatchNorm3d(base * 2), nn.LeakyReLU(0.2, True),
            nn.Conv3d(base * 2, base * 4, 4, 2, 1), nn.BatchNorm3d(base * 4), nn.LeakyReLU(0.2, True),
            nn.Conv3d(base * 4, 1, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def d_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    return 0.5 * ((d_real - 1.0) ** 2).mean() + 0.5 * (d_fake ** 2).mean()


def g_adv_loss(d_fake: torch.Tensor) -> torch.Tensor:
    return ((d_fake - 1.0) ** 2).mean()
