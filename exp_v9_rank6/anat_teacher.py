# -*- coding: utf-8 -*-
"""anat_teacher.py — Lightweight differentiable anatomical segmentation teachers
(AnatPerceptNet25D & AnatPerceptNet3D) trained strictly on 618 Train GT CTs + TotalSegmentator masks.

Exposes multi-scale internal features + 67-class official SynthRAD2025 organ logits
for zero-inference-overhead anatomical perceptual & organ-consistency supervision.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN  # 4095.0


def ct01_to_dual_soft(ct01: torch.Tensor) -> torch.Tensor:
    """Convert full-range [0,1] CT ([-1024, 3071] HU) to 2-window soft+full input along channel dim.
    Input: (B, K, ...) -> Output: (B, 2*K, ...) = [full_win, soft_win(-250..+350 HU)].
    """
    hu = ct01 * HU_RANGE + HU_MIN
    w_soft = torch.clamp((hu + 250.0) / 600.0, 0.0, 1.0)
    return torch.cat([ct01, w_soft], dim=1)


def _gn(c: int) -> nn.GroupNorm:
    g = min(16, c)
    while g > 1 and c % g != 0:
        g //= 2
    return nn.GroupNorm(g, c)


class _ConvGN2d(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            _gn(cout),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            _gn(cout),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AnatPerceptNet25D(nn.Module):
    """3-slice (6-ch full+soft) ResNet-34 U-Net teacher predicting 67 official organ classes."""

    def __init__(self, num_classes: int = 67, in_slices: int = 3, pretrained: bool = True):
        super().__init__()
        self.num_classes = int(num_classes)
        self.in_slices = int(in_slices)
        in_ch = in_slices * 2  # full + soft window

        enc = timm.create_model("resnet34", pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3, 4))
        # Adapt conv1 cleanly
        old = enc.conv1
        new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=(old.bias is not None))
        with torch.no_grad():
            if pretrained:
                wm = old.weight.mean(dim=1, keepdim=True) * (3.0 / float(in_ch))
                new.weight.copy_(wm.repeat(1, in_ch, 1, 1))
            else:
                nn.init.kaiming_normal_(new.weight, mode="fan_out", nonlinearity="relu")
        enc.conv1 = new
        self.enc = enc
        chs = list(enc.feature_info.channels())  # [64, 64, 128, 256, 512]

        self.d3 = _ConvGN2d(chs[4] + chs[3], 256)
        self.d2 = _ConvGN2d(256 + chs[2], 128)
        self.d1 = _ConvGN2d(128 + chs[1], 96)
        self.d0 = _ConvGN2d(96 + chs[0], 64)
        self.head = nn.Conv2d(64, self.num_classes, 1)

    def forward(
        self,
        ct3_01: torch.Tensor,
        return_feats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        h, w = ct3_01.shape[-2:]
        x = ct01_to_dual_soft(ct3_01)
        f0, f1, f2, f3, f4 = self.enc(x)
        u3 = self.d3(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        u0 = self.d0(torch.cat([F.interpolate(u1, size=f0.shape[-2:], mode="bilinear", align_corners=False), f0], dim=1))
        logits = self.head(F.interpolate(u0, size=(h, w), mode="bilinear", align_corners=False))
        if return_feats:
            return logits, [f2, f3, u2, u1, u0]
        return logits


class _ResConv3d(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, padding=1, bias=False)
        self.n1 = _gn(cout)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.n2 = _gn(cout)
        self.skip = nn.Conv3d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return self.act(h + self.skip(x))


class AnatPerceptNet3D(nn.Module):
    """Compact 4-level 3D ResUNet teacher (full+soft 2-ch) predicting 67 official organ classes."""

    def __init__(self, num_classes: int = 67, base: int = 20):
        super().__init__()
        self.num_classes = int(num_classes)
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 6
        self.e1 = _ResConv3d(2, c1)
        self.e2 = _ResConv3d(c1, c2)
        self.e3 = _ResConv3d(c2, c3)
        self.bot = _ResConv3d(c3, c4)
        self.d3 = _ResConv3d(c4 + c3, c3)
        self.d2 = _ResConv3d(c3 + c2, c2)
        self.d1 = _ResConv3d(c2 + c1, c1)
        self.head = nn.Conv3d(c1, self.num_classes, 1)

    def forward(
        self,
        ct_01: torch.Tensor,
        return_feats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        x = ct01_to_dual_soft(ct_01)
        f1 = self.e1(x)
        f2 = self.e2(F.avg_pool3d(f1, kernel_size=(1, 2, 2), stride=(1, 2, 2)))
        f3 = self.e3(F.avg_pool3d(f2, kernel_size=2, stride=2))
        fb = self.bot(F.avg_pool3d(f3, kernel_size=2, stride=2))
        u3 = self.d3(torch.cat([F.interpolate(fb, size=f3.shape[-3:], mode="trilinear", align_corners=False), f3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=f2.shape[-3:], mode="trilinear", align_corners=False), f2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=f1.shape[-3:], mode="trilinear", align_corners=False), f1], dim=1))
        logits = self.head(u1)
        if return_feats:
            return logits, [f2, f3, u2, u1]
        return logits
