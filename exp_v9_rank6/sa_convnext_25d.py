# -*- coding: utf-8 -*-
"""sa_convnext_25d.py — Scale-Anchored ConvNeXt-UNet++ (SA-ConvNeXt-2.5D).

Novel architecture tailored for quantitative CBCT-to-CT regression:
  1. Uses `convnext_small.fb_in22k_ft_in1k_384` (7x7 large-kernel depthwise convs)
     for superior long-range scatter/cupping removal and anatomical coherence.
  2. Solves two ConvNeXt weaknesses on quantitative CT synthesis:
     - LayerNorm scale attenuation -> Parallel **2D-BN ScaleAnchorPyramid** + zero-init
       **ScaleAnchorFiLM** injects cross-patient running-stat HU scale coordinates at every stage.
     - Coarse stride-4 stem -> Stride-2 2D-BN stem restores fine cortical-bone / airway
       edges inside a 5-level Residual Nested UNet++ decoder.
  3. Integrates proven SCIFE + MotionGate + FP32 2D rFFT bottleneck + shallow 32-ch bypass
     + 3-slice overlapping direct regression head.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.unetpp_enhanced import (
    MotionGatedSliceStem,
    SCIFEFrontEnd,
    SpectralBottleneckBlock,
    _ConvBlock,
)


def _adapt_conv2d_in(conv: nn.Conv2d, in_ch: int, base_ch: int = 10) -> nn.Conv2d:
    w = conv.weight.data
    w_mean = w.mean(dim=1, keepdim=True) * (3.0 / max(1, base_ch))
    new = nn.Conv2d(
        in_ch,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
        bias=(conv.bias is not None),
    )
    with torch.no_grad():
        new.weight.zero_()
        n_copy = min(base_ch, in_ch)
        new.weight[:, :n_copy].copy_(w_mean.repeat(1, n_copy, 1, 1))
        if conv.bias is not None and new.bias is not None:
            new.bias.copy_(conv.bias.data)
    return new


class ScaleAnchorFiLM(nn.Module):
    """Zero-initialized 2D-BN-anchored spatial+global FiLM modulation for LayerNorm features."""

    def __init__(self, anchor_ch: int, target_ch: int):
        super().__init__()
        mid = max(32, target_ch // 4)
        self.spatial = nn.Sequential(
            nn.Conv2d(anchor_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, target_ch * 2, 1, bias=True),
        )
        nn.init.zeros_(self.spatial[-1].weight)
        nn.init.zeros_(self.spatial[-1].bias)

    def forward(self, feat_ln: torch.Tensor, anchor_bn: torch.Tensor) -> torch.Tensor:
        if anchor_bn.shape[-2:] != feat_ln.shape[-2:]:
            anchor_bn = F.interpolate(anchor_bn, size=feat_ln.shape[-2:], mode="bilinear", align_corners=False)
        gb = self.spatial(anchor_bn)
        g, b = torch.chunk(gb, 2, dim=1)
        scale = 1.0 + 0.25 * torch.tanh(g)
        shift = 0.25 * torch.tanh(b)
        return feat_ln * scale + shift


class ScaleAnchorPyramid(nn.Module):
    """Lightweight pure 2D-BN pyramid restoring absolute physical attenuation coordinates & stride-2 edges."""

    def __init__(self, in_ch: int = 10, chs: tuple[int, ...] = (48, 64, 96, 128, 160)):
        super().__init__()
        self.s0 = nn.Sequential(
            nn.Conv2d(in_ch, chs[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(chs[0]),
            nn.SiLU(inplace=True),
            nn.Conv2d(chs[0], chs[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(chs[0]),
            nn.SiLU(inplace=True),
        )
        self.stages = nn.ModuleList()
        for i in range(1, len(chs)):
            self.stages.append(
                nn.Sequential(
                    nn.Conv2d(chs[i - 1], chs[i], 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(chs[i]),
                    nn.SiLU(inplace=True),
                )
            )
        self.chs = chs

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = [self.s0(x)]
        h = out[0]
        for st in self.stages:
            h = st(h)
            out.append(h)
        return out  # strides: [2, 4, 8, 16, 32]


class SAConvNeXtUNetPP(nn.Module):
    """Scale-Anchored ConvNeXt-Small + 2D-BN Pyramid + rFFT + 5-level Residual UNet++."""

    def __init__(
        self,
        in_channels: int = 10,
        out_channels: int = 3,
        backbone: str = "convnext_small.fb_in22k_ft_in1k_384",
        dch: tuple[int, ...] = (64, 96, 160, 288, 512),
        n_windows: int = 2,
        pretrained: bool = True,
        deep_sup: bool = True,
    ):
        super().__init__()
        self.base_in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.n_windows = max(1, int(n_windows))
        self.n_slices = self.base_in_channels // self.n_windows
        self.mid = self.n_slices // 2
        self.deep_sup = bool(deep_sup)
        self.dch = list(dch)
        self.N = len(self.dch)

        self.scife = SCIFEFrontEnd()
        self.motion_gate = MotionGatedSliceStem(n_slices=self.n_slices, n_windows=self.n_windows)

        # ConvNeXt backbone (strides 4, 8, 16, 32)
        enc = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        if hasattr(enc, "stem_0") and isinstance(enc.stem_0, nn.Conv2d):
            enc.stem_0 = _adapt_conv2d_in(enc.stem_0, in_channels, base_ch=in_channels)
        else:
            # Generic fallback for timm ConvNeXt naming
            for name, child in enc.named_children():
                if isinstance(child, nn.Sequential) and len(child) > 0 and isinstance(child[0], nn.Conv2d):
                    child[0] = _adapt_conv2d_in(child[0], in_channels, base_ch=in_channels)
                    break
        self.encoder = enc
        cnx_chs = list(enc.feature_info.channels())  # e.g. [96, 192, 384, 768]

        # Parallel 2D-BN Scale-Anchor Pyramid (strides 2, 4, 8, 16, 32)
        bn_chs = (48, 64, 96, 128, 160)
        self.anchor_pyr = ScaleAnchorPyramid(in_ch=in_channels, chs=bn_chs)
        self.scale_films = nn.ModuleList([ScaleAnchorFiLM(bn_chs[i + 1], cnx_chs[i]) for i in range(4)])

        # Project 5 levels: [stride-2 BN stem, anchored ConvNeXt S0..S3] -> dch
        self.proj = nn.ModuleList(
            [nn.Conv2d(bn_chs[0], self.dch[0], 1)]
            + [nn.Conv2d(cnx_chs[i], self.dch[i + 1], 1) for i in range(4)]
        )
        # FP32 2D rFFT bottleneck on deepest two stages (stride 16 & 32)
        self.fft_blocks = nn.ModuleDict({str(i): SpectralBottleneckBlock(self.dch[i]) for i in (3, 4)})

        # 5-level Residual Nested UNet++ Decoder
        self.blocks = nn.ModuleDict()
        for j in range(1, self.N):
            for i in range(0, self.N - j):
                cin = sum(self.dch[i] for _ in range(j)) + self.dch[i + 1]
                self.blocks[f"{i}_{j}"] = _ConvBlock(cin, self.dch[i], use_bn=False, use_res=True, use_scse=False)

        # Shallow full-res 32-ch projection + fusion
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.fullres_block = _ConvBlock(sum(self.dch[0] for _ in range(self.N)) + 32, self.dch[0], use_bn=False, use_res=True, use_scse=False)
        self.head = nn.Conv2d(self.dch[0], self.out_channels, 1)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            if self.head.bias is not None:
                self.head.bias.fill_(0.3)
        if self.deep_sup:
            self.aux_heads = nn.ModuleList([nn.Conv2d(self.dch[0], self.out_channels, 1) for _ in range(self.N)])
            with torch.no_grad():
                for h_mod in self.aux_heads:
                    h_mod.weight.mul_(0.1)
                    if h_mod.bias is not None:
                        h_mod.bias.fill_(0.3)

    def forward(
        self,
        x: torch.Tensor,
        vol_stats: torch.Tensor | None = None,
        mask_stack: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        h, w = x.shape[-2:]
        if self.n_windows == 2:
            x_w2 = x[:, self.n_slices : self.n_slices * 2]
            m_w2 = mask_stack[:, self.n_slices : self.n_slices * 2] if mask_stack is not None else None
            x_w2_cal = self.scife(x_w2, vol_stats, m_w2)
            m_w1 = mask_stack[:, : self.n_slices].to(x.dtype) if mask_stack is not None else (x[:, : self.n_slices] > 0).to(x.dtype)
            x_w1_cal = torch.clamp(x_w2_cal * (4095.0 / 2524.0), 0.0, 1.0) * m_w1
            x_cal = torch.cat([x_w1_cal, x_w2_cal], dim=1)
        else:
            x_cal = self.scife(x, vol_stats, mask_stack)

        x_full = self.motion_gate(x_cal)
        bn_feats = self.anchor_pyr(x_full)      # [s2, s4, s8, s16, s32]
        cnx_feats = self.encoder(x_full)        # [s4, s8, s16, s32]

        # Anchor ConvNeXt LayerNorm features with 2D-BN running-stat FiLM
        anchored = [bn_feats[0]] + [
            self.scale_films[i](cnx_feats[i], bn_feats[i + 1]) for i in range(4)
        ]

        x_nodes: dict[tuple[int, int], torch.Tensor] = {}
        for i in range(self.N):
            node = self.proj[i](anchored[i])
            if str(i) in self.fft_blocks:
                node = self.fft_blocks[str(i)](node)
            x_nodes[(i, 0)] = node

        for j in range(1, self.N):
            for i in range(0, self.N - j):
                parts = [x_nodes[(i, k)] for k in range(j)]
                up = F.interpolate(x_nodes[(i + 1, j - 1)], size=x_nodes[(i, 0)].shape[-2:], mode="bilinear", align_corners=False)
                parts.append(up)
                x_nodes[(i, j)] = self.blocks[f"{i}_{j}"](torch.cat(parts, dim=1))

        dec_feat = torch.cat([x_nodes[(0, j)] for j in range(self.N)], dim=1)
        dec_up = F.interpolate(dec_feat, size=(h, w), mode="bilinear", align_corners=False)
        full_feat = self.fullres_block(torch.cat([dec_up, self.in_proj(x_full)], dim=1))
        out = self.head(full_feat)

        if return_aux and self.deep_sup:
            aux = [
                self.aux_heads[j](F.interpolate(x_nodes[(0, j)], size=(h, w), mode="bilinear", align_corners=False))
                for j in range(self.N)
            ]
            return out, aux
        return out
