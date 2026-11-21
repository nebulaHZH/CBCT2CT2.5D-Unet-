#!/usr/bin/env python3
"""perceptual.py — VGG-19 感知损失 + SSIM 损失（纹理/结构监督）。

与 DINOv3 语义损失的区别：VGG 特征是**局部纹理/边缘**统计，直接对准 MS-SSIM 的短板；
DINOv3 是全局语义，二者不是一回事（本轮已验证 DINO 无效）。

用法（train_unet.py）：
    --perc_weight 0.02 --ssim_weight 0.1
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def hu01_to_rgb(x: torch.Tensor, win_lo: float, win_hi: float) -> torch.Tensor:
    hu = x * HU_RANGE + HU_MIN
    v = ((hu - win_lo) / max(win_hi - win_lo, 1e-6)).clamp(0, 1).repeat(1, 3, 1, 1)
    mean = torch.tensor(_MEAN, device=v.device, dtype=v.dtype).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=v.device, dtype=v.dtype).view(1, 3, 1, 1)
    return (v - mean) / std


class VGGPerceptual(nn.Module):
    """冻结 VGG-19 的多层特征 L1（按 GT 特征尺度归一化）。"""

    def __init__(self, win: tuple[float, float] = (-1024.0, 1000.0)):
        super().__init__()
        import timm

        self.net = timm.create_model("vgg19", pretrained=True, features_only=True)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.win = (float(win[0]), float(win[1]))

    def train(self, mode: bool = True):          # 永远 eval
        return super().train(False)

    def forward(self, pred01: torch.Tensor, gt01: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        p = hu01_to_rgb(pred01.float(), *self.win)
        g = hu01_to_rgb(gt01.float(), *self.win)
        with torch.no_grad():
            fg = self.net(g)
        fp = self.net(p)
        total = pred01.new_zeros(())
        for a, b in zip(fp, fg):
            scale = b.abs().mean().clamp(min=1e-6)
            total = total + F.l1_loss(a, b) / scale
        return total / max(len(fp), 1)


def _avg(x: torch.Tensor, k: int) -> torch.Tensor:
    return F.avg_pool2d(x, k, stride=1, padding=k // 2)


def ssim_loss(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor,
              win: int = 7) -> torch.Tensor:
    """1 - 体内 SSIM（均匀窗，data_range=1）。"""
    mp, mg = _avg(pred, win), _avg(gt, win)
    sp = (_avg(pred * pred, win) - mp * mp).clamp(min=0)
    sg = (_avg(gt * gt, win) - mg * mg).clamp(min=0)
    spg = _avg(pred * gt, win) - mp * mg
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mp * mg + c1) * (2 * spg + c2)) / ((mp * mp + mg * mg + c1) * (sp + sg + c2))
    m = mask
    return 1.0 - (ssim * m).sum() / m.sum().clamp(min=1.0)
