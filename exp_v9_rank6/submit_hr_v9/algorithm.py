# -*- coding: utf-8 -*-
"""algorithm.py — Self-contained v9 Heterogeneous 6-View Tri-Planar
({SE-ResNeXt-50, SA-ConvNeXt-2.5D} x {Axial, Coronal, Sagittal}) + 5-fold AnatGate-3DRefiner.

Zero dependency on training repo or teacher networks: only torch / timm / SimpleITK / numpy.
Inherits 100% of v8-safe container guards:
  - `_align_mask_to_image` (size/spacing/origin/direction mismatch)
  - Non-finite input sanitization & HU [-1024, 3071] clipping
  - Arbitrary-spacing adaptation (resample to 1x1x3 mm -> infer -> resample back)
  - Tall-Z sliding-window tiling in Coronal & Sagittal
  - Sequential `keep_on_cpu=True` GPU execution (< 5 GB VRAM even with 6 views!)
  - `_safe_2d_forward` & 3D refiner automatic FP32 fallback on non-finite AMP output
  - `is_large` speed guard + static 6-view fallback on any refiner exception
  - Exact `region` metadata parsing (AB / HN / TH) + T4 FP16 AMP compatibility
"""
from __future__ import annotations

import gc
import pathlib
import time
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import SimpleITK as sitk
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN
CBCT_LO, CBCT_HI = -1024.0, 1500.0
WIN1_RANGE = CBCT_HI - CBCT_LO

ANAT_ORDER = ("AB", "HN", "TH")
ANAT_TO_IDX = {"AB": 0, "HN": 1, "TH": 2}


def _normalize_region_code(region: object) -> str:
    if isinstance(region, dict):
        region = region.get("region") or region.get("label") or region.get("anatomy") or ""
    s = str(region).strip().upper()
    if s in ("AB", "ABD", "ABDOMEN", "PELVIS", "ABDOMEN_PELVIS", "ABDOMINAL"):
        return "AB"
    if s in ("HN", "HEAD", "NECK", "HEADNECK", "HEAD_NECK", "HEAD_AND_NECK", "HEAD-AND-NECK"):
        return "HN"
    if s in ("TH", "THO", "THORAX", "THORACIC", "CHEST", "LUNG"):
        return "TH"
    if "HEAD" in s or "NECK" in s:
        return "HN"
    if "THOR" in s or "CHEST" in s:
        return "TH"
    if "ABD" in s or "PELV" in s:
        return "AB"
    return ""


def _parse_region_oh(region: object) -> np.ndarray:
    vec = np.zeros((3,), dtype=np.float32)
    code = _normalize_region_code(region)
    idx = ANAT_TO_IDX.get(code)
    if idx is not None:
        vec[idx] = 1.0
    return vec


def _weights_to_log(w: Sequence[float]) -> np.ndarray:
    # Matches exp_v9_rank6/train_anatgate_3d_refiner.py verbatim ([0.02, 0.90] clip!)
    arr = np.clip(np.array(w, dtype=np.float32), 0.02, 0.90)
    arr = arr / arr.sum()
    return np.log(arr).astype(np.float32)


def _adapt_conv2d_in(conv: nn.Conv2d, in_ch: int, base_ch: int = 10) -> nn.Conv2d:
    w = conv.weight.data
    w_mean = w.mean(dim=1, keepdim=True) * (3.0 / max(1, base_ch))
    new = nn.Conv2d(
        in_ch, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
        conv.dilation, conv.groups, bias=(conv.bias is not None),
    )
    with torch.no_grad():
        new.weight.zero_()
        n_copy = min(base_ch, in_ch)
        new.weight[:, :n_copy].copy_(w_mean.repeat(1, n_copy, 1, 1))
        if conv.bias is not None and new.bias is not None:
            new.bias.copy_(conv.bias.data)
    return new


def _adapt_resnet_conv1(enc: nn.Module, in_ch: int, base_ch: int = 10) -> bool:
    for name, child in enc.named_children():
        if isinstance(child, nn.Conv2d) and child.in_channels == 3:
            setattr(enc, name, _adapt_conv2d_in(child, in_ch, base_ch=base_ch))
            return True
        if _adapt_resnet_conv1(child, in_ch, base_ch=base_ch):
            return True
    return False


class SCIFEFrontEnd(nn.Module):
    def __init__(self, stats_dim: int = 9, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(stats_dim, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, vol_stats: torch.Tensor | None, mask_stack: torch.Tensor | None) -> torch.Tensor:
        if vol_stats is None:
            return x
        raw = self.mlp(vol_stats.to(x.dtype))
        s = (1.0 + 0.25 * torch.tanh(raw[:, 0])).view(-1, 1, 1, 1)
        t = (0.25 * torch.tanh(raw[:, 1])).view(-1, 1, 1, 1)
        m = mask_stack.to(x.dtype) if mask_stack is not None else (x > 0).to(x.dtype)
        return torch.clamp(s * x + t, 0.0, 1.0) * m


class MotionGatedSliceStem(nn.Module):
    def __init__(self, n_slices: int = 5, feat_ch: int = 16, n_windows: int = 2):
        super().__init__()
        self.n_slices = n_slices
        self.n_windows = n_windows
        self.mid = n_slices // 2
        self.slice_enc = nn.Sequential(
            nn.Conv2d(n_windows, feat_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_ch),
            nn.SiLU(inplace=True),
        )
        self.gate_net = nn.Sequential(
            nn.Conv2d(feat_ch * 3, feat_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(feat_ch, 1, 1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        k = self.n_slices
        nw = self.n_windows
        xw = x.view(b, nw, k, h, w).permute(0, 2, 1, 3, 4).contiguous()
        f = self.slice_enc(xw.view(b * k, nw, h, w)).view(b, k, -1, h, w)
        f_mid = f[:, self.mid]
        xw_mid = xw[:, self.mid]
        out_slices = []
        for s in range(k):
            if s == self.mid:
                out_slices.append(xw_mid)
            else:
                fs = f[:, s]
                g_in = torch.cat([fs, f_mid, (fs - f_mid).abs()], dim=1)
                wt = torch.sigmoid(self.gate_net(g_in)[:, 0:1])
                out_slices.append(wt * xw[:, s] + (1.0 - wt) * xw_mid)
        stacked = torch.stack(out_slices, dim=1)
        return stacked.permute(0, 2, 1, 3, 4).reshape(b, c, h, w)


class _ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, use_bn: bool = False, use_res: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(cout) if use_bn else nn.GroupNorm(self._grp(cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(cout) if use_bn else nn.GroupNorm(self._grp(cout), cout)
        self.use_res = use_res
        if use_res:
            if cin == cout:
                self.shortcut: nn.Module = nn.Identity()
            else:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(cin, cout, 1, bias=False),
                    nn.BatchNorm2d(cout) if use_bn else nn.GroupNorm(self._grp(cout), cout),
                )

    @staticmethod
    def _grp(c: int) -> int:
        g = min(32, c)
        while g > 1 and c % g != 0:
            g //= 2
        return g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        if self.use_res:
            h = h + self.shortcut(x)
        return F.silu(h)


class SpectralBottleneckBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        mid = channels
        self.spec_mlp = nn.Sequential(
            nn.Conv2d(channels * 2, mid, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels * 2, 1, bias=True),
        )
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                xf = x.float()
                spec = torch.fft.rfft2(xf, norm="ortho")
                ri = torch.cat([spec.real, spec.imag], dim=1)
                r_out, i_out = torch.chunk(self.spec_mlp(ri), 2, dim=1)
                spatial = torch.fft.irfft2(torch.complex(r_out, i_out), s=(h, w), norm="ortho")
        else:
            xf = x.float()
            spec = torch.fft.rfft2(xf, norm="ortho")
            ri = torch.cat([spec.real, spec.imag], dim=1)
            r_out, i_out = torch.chunk(self.spec_mlp(ri), 2, dim=1)
            spatial = torch.fft.irfft2(torch.complex(r_out, i_out), s=(h, w), norm="ortho")
        return x + self.gamma * spatial.to(x.dtype)


class EnhancedUNetPP(nn.Module):
    """Exact state_dict mirror of SE-ResNeXt-50 EnhancedUNetPP."""

    def __init__(
        self,
        in_channels: int = 10,
        out_channels: int = 3,
        backbone: str = "seresnext50_32x4d",
        dch: tuple[int, ...] = (64, 96, 128, 256, 512),
        n_windows: int = 2,
        deep_sup: bool = True,
    ):
        super().__init__()
        self.base_in_channels = in_channels
        self.out_channels = out_channels
        self.n_windows = max(1, int(n_windows))
        self.n_slices = in_channels // self.n_windows
        self.mid = self.n_slices // 2
        self.deep_sup = deep_sup

        self.scife = SCIFEFrontEnd()
        self.motion_gate = MotionGatedSliceStem(n_slices=self.n_slices, n_windows=self.n_windows)
        enc = timm.create_model(backbone, pretrained=False, features_only=True, out_indices=(0, 1, 2, 3, 4))
        _adapt_resnet_conv1(enc, in_channels, base_ch=in_channels)
        self.encoder = enc
        chs = list(enc.feature_info.channels())
        self.N = min(len(chs), len(dch))
        chs = chs[: self.N]
        self.dch = list(dch[: self.N])

        self.proj = nn.ModuleList([nn.Conv2d(chs[i], self.dch[i], 1) for i in range(self.N)])
        self.fft_blocks = nn.ModuleDict({str(i): SpectralBottleneckBlock(self.dch[i]) for i in (3, 4) if i < self.N})
        self.blocks = nn.ModuleDict()
        for j in range(1, self.N):
            for i in range(0, self.N - j):
                cin = sum(self.dch[i] for _ in range(j)) + self.dch[i + 1]
                self.blocks[f"{i}_{j}"] = _ConvBlock(cin, self.dch[i], use_bn=False, use_res=True)

        self.in_proj = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.fullres_block = _ConvBlock(sum(self.dch[0] for _ in range(self.N)) + 32, self.dch[0], use_bn=False, use_res=True)
        self.head = nn.Conv2d(self.dch[0], out_channels, 1)
        if deep_sup:
            self.aux_heads = nn.ModuleList([nn.Conv2d(self.dch[0], out_channels, 1) for _ in range(self.N)])

    def forward(self, x: torch.Tensor, vol_stats: torch.Tensor | None = None, mask_stack: torch.Tensor | None = None) -> torch.Tensor:
        h, w = x.shape[-2:]
        if self.n_windows == 2:
            x_w2 = x[:, self.n_slices : self.n_slices * 2]
            m_w2 = mask_stack[:, self.n_slices : self.n_slices * 2] if mask_stack is not None else None
            x_w2_cal = self.scife(x_w2, vol_stats, m_w2)
            m_w1 = mask_stack[:, : self.n_slices].to(x.dtype) if mask_stack is not None else (x[:, : self.n_slices] > 0).to(x.dtype)
            x_w1_cal = torch.clamp(x_w2_cal * (HU_RANGE / WIN1_RANGE), 0.0, 1.0) * m_w1
            x_cal = torch.cat([x_w1_cal, x_w2_cal], dim=1)
        else:
            x_cal = self.scife(x, vol_stats, mask_stack)
        x_full = self.motion_gate(x_cal)
        feats = self.encoder(x_full)[: self.N]
        x_nodes: Dict[Tuple[int, int], torch.Tensor] = {}
        for i in range(self.N):
            node = self.proj[i](feats[i])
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
        return self.head(full_feat)


class ScaleAnchorFiLM(nn.Module):
    def __init__(self, anchor_ch: int, target_ch: int):
        super().__init__()
        mid = max(32, target_ch // 4)
        self.spatial = nn.Sequential(
            nn.Conv2d(anchor_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, target_ch * 2, 1, bias=True),
        )

    def forward(self, feat_ln: torch.Tensor, anchor_bn: torch.Tensor) -> torch.Tensor:
        if anchor_bn.shape[-2:] != feat_ln.shape[-2:]:
            anchor_bn = F.interpolate(anchor_bn, size=feat_ln.shape[-2:], mode="bilinear", align_corners=False)
        g, b = torch.chunk(self.spatial(anchor_bn), 2, dim=1)
        return feat_ln * (1.0 + 0.25 * torch.tanh(g)) + 0.25 * torch.tanh(b)


class ScaleAnchorPyramid(nn.Module):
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
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(chs[i - 1], chs[i], 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(chs[i]),
                nn.SiLU(inplace=True),
            )
            for i in range(1, len(chs))
        ])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        out = [self.s0(x)]
        h = out[0]
        for st in self.stages:
            h = st(h)
            out.append(h)
        return out


class SAConvNeXtUNetPP(nn.Module):
    """Exact state_dict mirror of exp_v9_rank6/sa_convnext_25d.py:SAConvNeXtUNetPP."""

    def __init__(
        self,
        in_channels: int = 10,
        out_channels: int = 3,
        backbone: str = "convnext_small.fb_in22k_ft_in1k_384",
        dch: tuple[int, ...] = (64, 96, 160, 288, 512),
        n_windows: int = 2,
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
        enc = timm.create_model(backbone, pretrained=False, features_only=True, out_indices=(0, 1, 2, 3))
        if hasattr(enc, "stem_0") and isinstance(enc.stem_0, nn.Conv2d):
            enc.stem_0 = _adapt_conv2d_in(enc.stem_0, in_channels, base_ch=in_channels)
        self.encoder = enc
        cnx_chs = list(enc.feature_info.channels())

        bn_chs = (48, 64, 96, 128, 160)
        self.anchor_pyr = ScaleAnchorPyramid(in_ch=in_channels, chs=bn_chs)
        self.scale_films = nn.ModuleList([ScaleAnchorFiLM(bn_chs[i + 1], cnx_chs[i]) for i in range(4)])
        self.proj = nn.ModuleList(
            [nn.Conv2d(bn_chs[0], self.dch[0], 1)]
            + [nn.Conv2d(cnx_chs[i], self.dch[i + 1], 1) for i in range(4)]
        )
        self.fft_blocks = nn.ModuleDict({str(i): SpectralBottleneckBlock(self.dch[i]) for i in (3, 4)})
        self.blocks = nn.ModuleDict()
        for j in range(1, self.N):
            for i in range(0, self.N - j):
                cin = sum(self.dch[i] for _ in range(j)) + self.dch[i + 1]
                self.blocks[f"{i}_{j}"] = _ConvBlock(cin, self.dch[i], use_bn=False, use_res=True)

        self.in_proj = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.fullres_block = _ConvBlock(sum(self.dch[0] for _ in range(self.N)) + 32, self.dch[0], use_bn=False, use_res=True)
        self.head = nn.Conv2d(self.dch[0], self.out_channels, 1)
        if self.deep_sup:
            self.aux_heads = nn.ModuleList([nn.Conv2d(self.dch[0], self.out_channels, 1) for _ in range(self.N)])

    def forward(self, x: torch.Tensor, vol_stats: torch.Tensor | None = None, mask_stack: torch.Tensor | None = None) -> torch.Tensor:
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
        bn_feats = self.anchor_pyr(x_full)
        cnx_feats = self.encoder(x_full)
        anchored = [bn_feats[0]] + [self.scale_films[i](cnx_feats[i], bn_feats[i + 1]) for i in range(4)]

        x_nodes: Dict[Tuple[int, int], torch.Tensor] = {}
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
        return self.head(full_feat)


class ResConv3dBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        g = 8 if cout % 8 == 0 else 4
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, cout)
        self.skip = nn.Conv3d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class AnatGate3DRefiner(nn.Module):
    """Exact state_dict mirror of exp_v9_rank6/train_anatgate_3d_refiner.py:AnatGate3DRefiner."""

    def __init__(
        self,
        n_views: int,
        w_init: Sequence[float],
        w_init_by_anat: Dict[str, Sequence[float]] | None = None,
        base_ch: int = 24,
        res_min: float = 0.035,
        res_max: float = 0.095,
    ):
        super().__init__()
        self.n_views = int(n_views)
        self.res_min = float(res_min)
        self.res_delta = float(res_max - res_min)
        g_log = _weights_to_log(w_init)
        self.register_buffer("logits_init", torch.from_numpy(g_log).view(1, n_views, 1, 1, 1))
        rows = [
            _weights_to_log(w_init_by_anat[an]) if (w_init_by_anat and an in w_init_by_anat) else g_log.copy()
            for an in ANAT_ORDER
        ]
        self.register_buffer("logits_init_by_anat", torch.from_numpy(np.stack(rows, axis=0)))

        in_ch = n_views + 5
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3
        self.e1 = ResConv3dBlock(in_ch, c1)
        self.e2 = ResConv3dBlock(c1, c2)
        self.bot = ResConv3dBlock(c2, c3)
        self.reg_bot = nn.Linear(3, c3, bias=False)
        self.reg_d1 = nn.Linear(3, c1, bias=False)
        self.d2 = ResConv3dBlock(c3 + c2, c2)
        self.d1 = ResConv3dBlock(c2 + c1, c1)
        self.head = nn.Conv3d(c1, n_views + 1, 1, bias=True)
        self.unc_gate = nn.Sequential(
            nn.Conv3d(2, 8, 3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv3d(8, 1, 1, bias=True),
        )

    def forward(self, views, cb_w1, cb_w2, mk, region_oh):
        v_std = views.std(dim=1, keepdim=True, unbiased=False)
        v_rng = views.max(dim=1, keepdim=True).values - views.min(dim=1, keepdim=True).values
        x = torch.cat([views, v_std, v_rng, cb_w1, cb_w2, mk], dim=1)
        f1 = self.e1(x)
        f2 = self.e2(F.avg_pool3d(f1, kernel_size=(1, 2, 2), stride=(1, 2, 2)))
        fb = self.bot(F.avg_pool3d(f2, kernel_size=2, stride=2))
        roh = region_oh.to(fb.dtype)
        fb = fb + self.reg_bot(roh)[:, :, None, None, None]
        u2 = self.d2(torch.cat([F.interpolate(fb, size=f2.shape[-3:], mode="trilinear", align_corners=False), f2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=f1.shape[-3:], mode="trilinear", align_corners=False), f1], dim=1))
        u1 = u1 + self.reg_d1(roh)[:, :, None, None, None]
        out = self.head(u1)

        has_reg = (roh.sum(dim=1, keepdim=True) > 0.5).view(-1, 1, 1, 1, 1)
        anat_prior = torch.matmul(roh.float(), self.logits_init_by_anat.float()).view(-1, self.n_views, 1, 1, 1)
        prior_logits = torch.where(has_reg, anat_prior.to(self.logits_init.dtype), self.logits_init)

        wts = F.softmax(out[:, : self.n_views] + prior_logits.to(out.dtype), dim=1)
        bound = self.res_min + self.res_delta * torch.sigmoid(self.unc_gate(torch.cat([v_std, v_rng], dim=1)))
        delta = bound * torch.tanh(out[:, self.n_views : self.n_views + 1])
        return torch.clamp((wts * views).sum(dim=1, keepdim=True) + delta, 0.0, 1.0)


def _pad_1d_symmetric(arr: np.ndarray, min_len: int, axis: int, pad_val: float) -> Tuple[np.ndarray, int]:
    cur = arr.shape[axis]
    if cur >= min_len:
        return arr, 0
    pad_total = min_len - cur
    p0 = pad_total // 2
    pads = [(0, 0)] * arr.ndim
    pads[axis] = (p0, pad_total - p0)
    return np.pad(arr, pads, mode="constant", constant_values=pad_val), p0


def _pad_to_min_hw(arr: np.ndarray, min_h: int, min_w: int, pad_val: float) -> Tuple[np.ndarray, int, int]:
    _, H, W = arr.shape
    ph, pw = max(0, min_h - H), max(0, min_w - W)
    if ph == 0 and pw == 0:
        return arr, 0, 0
    pt, pl = ph // 2, pw // 2
    return np.pad(arr, ((0, 0), (pt, ph - pt), (pl, pw - pl)), mode="constant", constant_values=pad_val), pt, pl


def _pad_3d_min(arr: np.ndarray, min_d: int, min_h: int, min_w: int, pad_val: float) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    D, H, W = arr.shape
    pd, ph, pw = max(0, min_d - D), max(0, min_h - H), max(0, min_w - W)
    if pd == 0 and ph == 0 and pw == 0:
        return arr, (0, 0, 0)
    ptd, pth, ptw = pd // 2, ph // 2, pw // 2
    return np.pad(arr, ((ptd, pd - ptd), (pth, ph - pth), (ptw, pw - ptw)), mode="constant", constant_values=pad_val), (ptd, pth, ptw)


def _tile_starts(length: int, patch: int, stride: int) -> List[int]:
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def _make_1d_blend_window(length: int) -> np.ndarray:
    return np.clip(np.hanning(length + 2)[1:-1], 0.05, 1.0).astype(np.float32)


def _make_2d_blend_window(patch_xy: int) -> np.ndarray:
    c1 = _make_1d_blend_window(patch_xy)
    return np.outer(c1, c1).astype(np.float32)


def _make_3d_blend_window(pd: int, ph: int, pw: int) -> np.ndarray:
    return (_make_1d_blend_window(pd)[:, None, None] * _make_1d_blend_window(ph)[None, :, None] * _make_1d_blend_window(pw)[None, None, :]).astype(np.float32)


def _compute_stats9_full(cb_hu: np.ndarray, mk: np.ndarray) -> np.ndarray:
    b = mk > 0.5
    if not np.any(b):
        return np.zeros((9,), dtype=np.float32)
    raw = np.nan_to_num(cb_hu[b], nan=HU_MIN, posinf=HU_MAX, neginf=HU_MIN)
    vals = np.clip((raw - HU_MIN) / HU_RANGE, 0.0, 1.0).astype(np.float32)
    if vals.size < 16 or not np.all(np.isfinite(vals)):
        return np.zeros((9,), dtype=np.float32)
    qs = np.percentile(vals, [5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0]).astype(np.float32)
    out = np.concatenate([qs, [np.float32(vals.mean()), np.float32(vals.std())]]).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)


def _safe_2d_forward(net, xb, mb, vsb, amp_dtype, use_amp, use_tta):
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        p = torch.clamp(net(xb, vol_stats=vsb, mask_stack=mb), 0.0, 1.0).float()
        if use_tta:
            pf = torch.clamp(net(xb.flip(-1), vol_stats=vsb, mask_stack=mb.flip(-1)), 0.0, 1.0).float()
            p = 0.5 * (p + pf.flip(-1))
    if not torch.isfinite(p).all():
        print("[v9-safe] WARNING: non-finite 2D AMP output; retrying batch in fp32", flush=True)
        with torch.amp.autocast("cuda", enabled=False):
            xb32, mb32, vsb32 = xb.float(), mb.float(), vsb.float()
            p = torch.clamp(net(xb32, vol_stats=vsb32, mask_stack=mb32), 0.0, 1.0).float()
            if use_tta:
                pf = torch.clamp(net(xb32.flip(-1), vol_stats=vsb32, mask_stack=mb32.flip(-1)), 0.0, 1.0).float()
                p = 0.5 * (p + pf.flip(-1))
        p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
    return p


def _build_view_from_ckpt(ckpt_path: Union[str, pathlib.Path]) -> Tuple[nn.Module, dict]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cargs = dict(ck.get("args", {}))
    arch = str(cargs.get("arch", "seresnext"))
    in_ch = int(cargs.get("in_channels", 10))
    out_ch = int(cargs.get("out_channels", 3))
    n_win = int(cargs.get("n_windows", 2))
    if arch == "sa_convnext":
        net: nn.Module = SAConvNeXtUNetPP(
            in_channels=in_ch, out_channels=out_ch,
            backbone=str(cargs.get("backbone", "convnext_small.fb_in22k_ft_in1k_384")),
            n_windows=n_win, deep_sup=True,
        )
    else:
        net = EnhancedUNetPP(
            in_channels=in_ch, out_channels=out_ch,
            backbone=str(cargs.get("backbone", "seresnext50_32x4d")),
            n_windows=n_win, deep_sup=bool(cargs.get("deep_sup", True)),
        )
    sd = {k: (v.float() if torch.is_floating_point(v) and v.dtype != torch.float32 else v) for k, v in ck["model_state_dict"].items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net, {"patch_xy": 384, "stride_xy": 192, "n_slices": in_ch // n_win, "tta": True, "arch": arch}


def _predict_axial(net, cb_hu, mk_np, vol_stats, meta, device, amp_dtype, tile_batch=8, use_tta=True):
    D, H, W = cb_hu.shape
    az = [z for z in range(D) if np.any(mk_np[z] > 0.5)]
    if not az:
        return np.zeros((D, H, W), dtype=np.float32)
    P = meta["patch_xy"]
    stride = meta["stride_xy"] if device.type == "cuda" else max(meta["stride_xy"], 256)
    half = meta["n_slices"] // 2
    cb_pad, pt, pl = _pad_to_min_hw(cb_hu, P, P, HU_MIN)
    mk_pad, _, _ = _pad_to_min_hw(mk_np, P, P, 0.0)
    _, Hp, Wp = cb_pad.shape
    cb_full = np.clip((cb_pad - HU_MIN) / HU_RANGE, 0.0, 1.0).astype(np.float32) * mk_pad
    cb_win1 = np.clip(cb_full * (HU_RANGE / WIN1_RANGE), 0.0, 1.0).astype(np.float32) * mk_pad
    vs_t = torch.from_numpy(vol_stats).float().to(device).unsqueeze(0)
    ys, xs = _tile_starts(Hp, P, stride), _tile_starts(Wp, P, stride)
    blend_w = _make_2d_blend_window(P)
    pred_acc = np.zeros((D, Hp, Wp), dtype=np.float32)
    weight_acc = np.zeros((D, Hp, Wp), dtype=np.float32)
    z_wts = (0.25, 0.50, 0.25)
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    bx, bm, tmeta = [], [], []

    def _flush():
        if not bx:
            return
        xb = torch.stack(bx, 0).to(device, non_blocking=True)
        mb = torch.stack(bm, 0).to(device, non_blocking=True)
        p_np = _safe_2d_forward(net, xb, mb, vs_t.expand(xb.shape[0], -1), amp_dtype, use_amp, use_tta).cpu().numpy()
        for out_p, (zc, y0, x0) in zip(p_np, tmeta):
            for ki, dz in enumerate((-1, 0, 1)):
                zt = zc + dz
                if 0 <= zt < D:
                    zw = z_wts[ki] * blend_w
                    pred_acc[zt, y0:y0+P, x0:x0+P] += out_p[ki] * zw
                    weight_acc[zt, y0:y0+P, x0:x0+P] += zw
        bx.clear(); bm.clear(); tmeta.clear()

    for zc in range(max(0, az[0] - 1), min(D - 1, az[-1] + 1) + 1):
        z_idxs = [max(0, min(D - 1, zz)) for zz in range(zc - half, zc + half + 1)]
        sl_w1, sl_w2, sl_mk = cb_win1[z_idxs], cb_full[z_idxs], mk_pad[z_idxs]
        for y0 in ys:
            for x0 in xs:
                if not np.any(sl_mk[:, y0:y0+P, x0:x0+P] > 0.5):
                    continue
                bx.append(torch.from_numpy(np.concatenate([sl_w1[:, y0:y0+P, x0:x0+P], sl_w2[:, y0:y0+P, x0:x0+P]], 0)))
                msl = torch.from_numpy(sl_mk[:, y0:y0+P, x0:x0+P])
                bm.append(torch.cat([msl, msl], 0))
                tmeta.append((zc, y0, x0))
                if len(bx) >= tile_batch:
                    _flush()
    _flush()
    return (pred_acc / np.maximum(weight_acc, 1e-6))[:, pt:pt+H, pl:pl+W] * mk_np


def _predict_ortho(net, plane, cb_hu, mk_np, vol_stats, z_scale, meta, device, amp_dtype, slice_stride=2, tile_batch=8, use_tta=True, stride_xy_override=None):
    is_cor = (plane == "coronal")
    D, H, W = cb_hu.shape
    active = np.flatnonzero((mk_np > 0.5).any(axis=(0, 2) if is_cor else (0, 1)))
    if active.size == 0:
        return np.zeros((D, H, W), dtype=np.float32)
    P = meta["patch_xy"]
    base_stride = int(stride_xy_override) if stride_xy_override is not None else meta["stride_xy"]
    stride = base_stride if device.type == "cuda" else max(base_stride, 256)
    half = meta["n_slices"] // 2
    D_iso = max(D, int(round(D * z_scale)))
    D_iso_pad = max(D_iso, P)
    lim = H if is_cor else W
    c_lo, c_hi = max(0, int(active[0]) - 1), min(lim - 1, int(active[-1]) + 1)

    cb_p, pad_off = _pad_1d_symmetric(cb_hu, P, axis=(2 if is_cor else 1), pad_val=HU_MIN)
    mk_p, _ = _pad_1d_symmetric(mk_np, P, axis=(2 if is_cor else 1), pad_val=0.0)
    Lp = cb_p.shape[2 if is_cor else 1]
    cb_full_nat = np.clip((cb_p - HU_MIN) / HU_RANGE, 0.0, 1.0).astype(np.float32) * mk_p

    vs_t = torch.from_numpy(vol_stats).float().to(device).unsqueeze(0)
    zs, us = _tile_starts(D_iso_pad, P, stride), _tile_starts(Lp, P, stride)
    tall_z = len(zs) > 1
    b1d_p = _make_1d_blend_window(P)
    b1d = b1d_p[None, :]
    b2d = np.outer(b1d_p, b1d_p).astype(np.float32)
    pt_z = (D_iso_pad - D_iso) // 2
    pb_z = D_iso_pad - D_iso - pt_z

    if tall_z:
        acc_shape = (D_iso_pad, H, Lp) if is_cor else (D_iso_pad, Lp, W)
        pred_iso_acc = np.zeros(acc_shape, dtype=np.float32)
        wt_iso_acc = np.zeros(acc_shape, dtype=np.float32)
    else:
        acc_shape = (D, H, Lp) if is_cor else (D, Lp, W)
        pred_acc = np.zeros(acc_shape, dtype=np.float32)
        wt_acc = np.zeros(acc_shape, dtype=np.float32)

    cwts = (0.25, 0.50, 0.25)
    centers = list(range(c_lo, c_hi + 1, max(1, int(slice_stride))))
    if centers[-1] != c_hi:
        centers.append(c_hi)
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    bx, bm, tmeta = [], [], []

    def _flush():
        if not bx:
            return
        xb = torch.stack(bx, 0).to(device, non_blocking=True)
        mb = torch.stack(bm, 0).to(device, non_blocking=True)
        p = _safe_2d_forward(net, xb, mb, vs_t.expand(xb.shape[0], -1), amp_dtype, use_amp, use_tta)
        if tall_z:
            p_np = p.cpu().numpy()
            for out_p, (cc, z0, u0) in zip(p_np, tmeta):
                for ki, dc in enumerate((-1, 0, 1)):
                    ct = cc + dc
                    if 0 <= ct < lim:
                        cw = cwts[ki] * b2d
                        if is_cor:
                            pred_iso_acc[z0:z0+P, ct, u0:u0+P] += out_p[ki] * cw
                            wt_iso_acc[z0:z0+P, ct, u0:u0+P] += cw
                        else:
                            pred_iso_acc[z0:z0+P, u0:u0+P, ct] += out_p[ki] * cw
                            wt_iso_acc[z0:z0+P, u0:u0+P, ct] += cw
        else:
            p_np = F.interpolate(p[:, :, pt_z:pt_z+D_iso, :], size=(D, P), mode="bilinear", align_corners=False).cpu().numpy()
            for out_p, (cc, _z0, u0) in zip(p_np, tmeta):
                for ki, dc in enumerate((-1, 0, 1)):
                    ct = cc + dc
                    if 0 <= ct < lim:
                        cw = cwts[ki] * b1d
                        if is_cor:
                            pred_acc[:, ct, u0:u0+P] += out_p[ki] * cw
                            wt_acc[:, ct, u0:u0+P] += cw
                        else:
                            pred_acc[:, u0:u0+P, ct] += out_p[ki] * cw
                            wt_acc[:, u0:u0+P, ct] += cw
        bx.clear(); bm.clear(); tmeta.clear()

    for cc in centers:
        idxs = [max(0, min(lim - 1, q)) for q in range(cc - half, cc + half + 1)]
        if is_cor:
            sl_nat = torch.from_numpy(cb_full_nat[:, idxs, :].transpose(1, 0, 2).copy())
            mk_nat = torch.from_numpy(mk_p[:, idxs, :].transpose(1, 0, 2).copy())
        else:
            sl_nat = torch.from_numpy(cb_full_nat[:, :, idxs].transpose(2, 0, 1).copy())
            mk_nat = torch.from_numpy(mk_p[:, :, idxs].transpose(2, 0, 1).copy())
        sl_iso = F.interpolate(sl_nat.unsqueeze(0), size=(D_iso, Lp), mode="bilinear", align_corners=False).squeeze(0)
        mk_iso = F.interpolate(mk_nat.unsqueeze(0), size=(D_iso, Lp), mode="nearest").squeeze(0)
        if pb_z > 0 or pt_z > 0:
            sl_iso = F.pad(sl_iso, (0, 0, pt_z, pb_z), mode="constant", value=0.0)
            mk_iso = F.pad(mk_iso, (0, 0, pt_z, pb_z), mode="constant", value=0.0)
        sl_full = sl_iso * mk_iso
        sl_win1 = torch.clamp(sl_full * (HU_RANGE / WIN1_RANGE), 0.0, 1.0) * mk_iso
        for z0 in zs:
            for u0 in us:
                m_sl = mk_iso[:, z0:z0+P, u0:u0+P]
                if not torch.any(m_sl > 0.5):
                    continue
                bx.append(torch.cat([sl_win1[:, z0:z0+P, u0:u0+P], sl_full[:, z0:z0+P, u0:u0+P]], dim=0))
                bm.append(torch.cat([m_sl, m_sl], dim=0))
                tmeta.append((cc, z0, u0))
                if len(bx) >= tile_batch:
                    _flush()
    _flush()

    if tall_z:
        pred_iso = (pred_iso_acc / np.maximum(wt_iso_acc, 1e-6))
        pred_iso = pred_iso[pt_z:pt_z+D_iso, :, pad_off:pad_off+W] if is_cor else pred_iso[pt_z:pt_z+D_iso, pad_off:pad_off+H, :]
        pred01 = np.empty((D, H, W), dtype=np.float32)
        for h0 in range(0, H, 64):
            h1 = min(H, h0 + 64)
            chunk = torch.from_numpy(pred_iso[:, h0:h1, :].transpose(1, 0, 2).copy()).unsqueeze(1)
            pred01[:, h0:h1, :] = F.interpolate(chunk, size=(D, W), mode="bilinear", align_corners=False).squeeze(1).numpy().transpose(1, 0, 2)
    else:
        raw = pred_acc / np.maximum(wt_acc, 1e-6)
        pred01 = raw[:, :, pad_off:pad_off+W] if is_cor else raw[:, pad_off:pad_off+H, :]
    return pred01 * mk_np


class Hetero6ViewSctPredictor:
    """Self-contained 6-view heterogeneous Tri-Planar + 5-fold AnatGate-3DRefiner predictor."""

    def __init__(
        self,
        view_specs: Sequence[Tuple[str, str, Union[str, pathlib.Path]]],  # [(tag, plane, ckpt_path), ...]
        refiner_ckpts: Sequence[Union[str, pathlib.Path]] | None = None,
        static_weights: Sequence[float] = (0.287, 0.096, 0.045, 0.195, 0.208, 0.168),
        static_weights_by_anat: Dict[str, Sequence[float]] | None = None,
        slice_stride: int = 2,
        device: Union[str, torch.device, None] = None,
        force_amp_dtype: torch.dtype | None = None,
        keep_on_cpu: bool = True,
    ) -> None:
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.dev.type == "cuda":
            # Prefer float16 (10-bit mantissa: ~0.24 HU vs fp32) over bfloat16 (7-bit: ~3.25 HU vs fp32);
            # _safe_2d_forward and _run_refiners automatically fall back to fp32 on any non-finite batch.
            self.amp_dtype = force_amp_dtype if force_amp_dtype is not None else torch.float16
        else:
            self.amp_dtype = torch.float32
        self.slice_stride = max(1, int(slice_stride))
        self.keep_on_cpu = bool(keep_on_cpu)
        self.static_weights = tuple(float(w) for w in static_weights)
        self.static_weights_by_anat = {k: tuple(float(x) for x in v) for k, v in static_weights_by_anat.items()} if static_weights_by_anat else None

        self.views: List[Tuple[str, str, nn.Module, dict]] = []
        for tag, plane, ck_p in view_specs:
            net, meta = _build_view_from_ckpt(ck_p)
            self.views.append((tag, plane, net, meta))

        self.refiners: List[AnatGate3DRefiner] = []
        for rp in (refiner_ckpts or []):
            ck = torch.load(str(rp), map_location="cpu", weights_only=False)
            rnet = AnatGate3DRefiner(
                n_views=int(ck["n_views"]),
                w_init=ck["w_init"],
                w_init_by_anat=ck["w_init_by_anat"],
            )
            rnet.load_state_dict(ck["model_state_dict"], strict=True)
            rnet.eval()
            self.refiners.append(rnet)

        if self.refiners and not self.static_weights_by_anat:
            ck0 = torch.load(str(list(refiner_ckpts)[0]), map_location="cpu", weights_only=False)
            self.static_weights = tuple(float(x) for x in ck0["w_init"])
            self.static_weights_by_anat = {k: tuple(float(x) for x in v) for k, v in ck0["w_init_by_anat"].items()}

        if not self.keep_on_cpu and self.dev.type == "cuda":
            for _, _, net, _ in self.views:
                net.to(self.dev)
            for rn in self.refiners:
                rn.to(self.dev)

    def _run_on_dev(self, model: nn.Module, fn):
        if self.keep_on_cpu and self.dev.type == "cuda":
            model.to(self.dev)
        try:
            return fn(model)
        finally:
            if self.keep_on_cpu and self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
                model.to("cpu")
                torch.cuda.empty_cache()

    @torch.no_grad()
    def _run_refiners(self, view_preds, cb_w1, cb_w2, mk_np, region_oh, pz=32, pxy=160, sz=16, sxy=80, tile_batch=6):
        D, H, W = mk_np.shape
        cb1, (ptd, pth, ptw) = _pad_3d_min(cb_w1, pz, pxy, pxy, 0.0)
        cb2, _ = _pad_3d_min(cb_w2, pz, pxy, pxy, 0.0)
        mk, _ = _pad_3d_min(mk_np, pz, pxy, pxy, 0.0)
        v_pads = np.stack([_pad_3d_min(vp, pz, pxy, pxy, 0.0)[0] for vp in view_preds], axis=0)
        Dp, Hp, Wp = mk.shape

        zs, ys, xs = _tile_starts(Dp, pz, sz), _tile_starts(Hp, pxy, sxy), _tile_starts(Wp, pxy, sxy)
        n_tiles = len(zs) * len(ys) * len(xs)
        win = _make_3d_blend_window(pz, pxy, pxy)
        pred_acc = np.zeros((Dp, Hp, Wp), dtype=np.float32)
        wt_acc = np.zeros((Dp, Hp, Wp), dtype=np.float32)
        reg_base = torch.from_numpy(region_oh).float().to(self.dev).unsqueeze(0)
        use_amp = self.dev.type == "cuda" and self.amp_dtype != torch.float32
        use_tta = (self.dev.type == "cuda") and (n_tiles <= 120)
        print(f"[v9-hetero6] refiner grid=({len(zs)}x{len(ys)}x{len(xs)}={n_tiles}) tta={use_tta}", flush=True)

        if self.keep_on_cpu and self.dev.type == "cuda":
            for rn in self.refiners:
                rn.to(self.dev)
        try:
            bv, bw1, bw2, bmk, coords = [], [], [], [], []

            def _flush():
                if not bv:
                    return
                vt = torch.stack(bv, 0).to(self.dev, non_blocking=True)
                w1t = torch.stack(bw1, 0).to(self.dev, non_blocking=True)
                w2t = torch.stack(bw2, 0).to(self.dev, non_blocking=True)
                mkt = torch.stack(bmk, 0).to(self.dev, non_blocking=True)
                rt = reg_base.expand(vt.shape[0], -1)
                p_sum = torch.zeros((vt.shape[0], 1, pz, pxy, pxy), device=self.dev, dtype=torch.float32)
                for rn in self.refiners:
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=use_amp):
                        p = rn(vt, w1t, w2t, mkt, rt).float()
                        if use_tta:
                            pf = rn(vt.flip(-1), w1t.flip(-1), w2t.flip(-1), mkt.flip(-1), rt).float()
                            p = 0.5 * (p + pf.flip(-1))
                    if not torch.isfinite(p).all():
                        print("[v9-hetero6] WARNING: non-finite 3D refiner AMP output; retrying fp32", flush=True)
                        with torch.amp.autocast("cuda", enabled=False):
                            p = rn(vt.float(), w1t.float(), w2t.float(), mkt.float(), rt.float()).float()
                            if use_tta:
                                pf = rn(vt.float().flip(-1), w1t.float().flip(-1), w2t.float().flip(-1), mkt.float().flip(-1), rt.float()).float()
                                p = 0.5 * (p + pf.flip(-1))
                        p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
                    p_sum = p_sum + p
                p_np = (p_sum / float(len(self.refiners))).squeeze(1).cpu().numpy()
                for out_p, (z0, y0, x0) in zip(p_np, coords):
                    pred_acc[z0:z0+pz, y0:y0+pxy, x0:x0+pxy] += out_p * win
                    wt_acc[z0:z0+pz, y0:y0+pxy, x0:x0+pxy] += win
                bv.clear(); bw1.clear(); bw2.clear(); bmk.clear(); coords.clear()

            for z0 in zs:
                for y0 in ys:
                    for x0 in xs:
                        sl = (slice(z0, z0+pz), slice(y0, y0+pxy), slice(x0, x0+pxy))
                        if not np.any(mk[sl] > 0.5):
                            continue
                        bv.append(torch.from_numpy(v_pads[(slice(None),) + sl]))
                        bw1.append(torch.from_numpy(cb1[sl]).unsqueeze(0))
                        bw2.append(torch.from_numpy(cb2[sl]).unsqueeze(0))
                        bmk.append(torch.from_numpy(mk[sl]).unsqueeze(0))
                        coords.append((z0, y0, x0))
                        if len(bv) >= tile_batch:
                            _flush()
            _flush()
        finally:
            if self.keep_on_cpu and self.dev.type == "cuda":
                for rn in self.refiners:
                    rn.to("cpu")
                torch.cuda.empty_cache()

        out01 = (pred_acc / np.maximum(wt_acc, 1e-6))[ptd:ptd+D, pth:pth+H, ptw:ptw+W]
        return np.nan_to_num(out01, nan=0.0, posinf=1.0, neginf=0.0)

    def _align_mask_to_image(self, image: sitk.Image, mask: sitk.Image) -> sitk.Image:
        if (
            mask.GetSize() != image.GetSize()
            or not np.allclose(mask.GetSpacing(), image.GetSpacing(), atol=1e-3)
            or not np.allclose(mask.GetOrigin(), image.GetOrigin(), atol=1e-2)
            or not np.allclose(mask.GetDirection(), image.GetDirection(), atol=1e-3)
        ):
            print(f"[v9-hetero6] Aligning mask {mask.GetSize()} sp={mask.GetSpacing()} -> image {image.GetSize()} sp={image.GetSpacing()}", flush=True)
            mask = sitk.Resample(sitk.Cast(mask, sitk.sitkUInt8), image, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        return mask

    @torch.no_grad()
    def _run_native(self, image: sitk.Image, mask: sitk.Image, region: object = "") -> sitk.Image:
        t0 = time.perf_counter()
        mask = self._align_mask_to_image(image, mask)
        cb_raw = sitk.GetArrayFromImage(image).astype(np.float32)
        if not np.all(np.isfinite(cb_raw)):
            n_bad = int((~np.isfinite(cb_raw)).sum())
            print(f"[v9-hetero6] WARNING: sanitized {n_bad} non-finite voxels in input CBCT", flush=True)
            cb_raw = np.nan_to_num(cb_raw, nan=HU_MIN, posinf=HU_MAX, neginf=HU_MIN)
        cb_hu = np.clip(cb_raw, HU_MIN, HU_MAX)
        del cb_raw

        mk_np = (sitk.GetArrayFromImage(mask) > 0).astype(np.float32)
        if not np.any(mk_np > 0.5):
            out = sitk.GetImageFromArray(np.full_like(cb_hu, HU_MIN, dtype=np.float32))
            out.CopyInformation(image)
            return out

        sx, sy, sz = image.GetSpacing()
        z_scale_cor = float(np.clip(float(sz) / max(float(sx), 1e-4), 0.5, 6.0))
        z_scale_sag = float(np.clip(float(sz) / max(float(sy), 1e-4), 0.5, 6.0))
        D, H, W = cb_hu.shape
        is_large = (D * max(z_scale_cor, z_scale_sag) > 384.0) or (H * W > 520 * 520) or (D > 125)
        vol_stats = _compute_stats9_full(cb_hu, mk_np)
        region_code = _normalize_region_code(region)
        region_oh = _parse_region_oh(region)
        use_tta = (self.dev.type == "cuda")
        use_tta_long = use_tta and (not is_large)
        stride_long_xy = 256 if is_large else None
        tb = 8 if self.dev.type == "cuda" else 2
        print(
            f"[v9-hetero6] shape={cb_hu.shape} sp=({sx:.3f},{sy:.3f},{sz:.3f}) "
            f"region={region_code or 'UNK'} is_large={is_large} long_stride={self.slice_stride} "
            f"long_tta={use_tta_long} amp={self.amp_dtype}",
            flush=True,
        )

        view_preds: List[np.ndarray] = []
        for tag, plane, net, meta in self.views:
            tv = time.perf_counter()
            if plane == "axial":
                vp = self._run_on_dev(
                    net,
                    lambda m, _meta=meta: _predict_axial(m, cb_hu, mk_np, vol_stats, _meta, self.dev, self.amp_dtype, tile_batch=tb, use_tta=use_tta),
                )
            else:
                z_sc = z_scale_cor if plane == "coronal" else z_scale_sag
                vp = self._run_on_dev(
                    net,
                    lambda m, _pl=plane, _zs=z_sc, _meta=meta: _predict_ortho(
                        m, _pl, cb_hu, mk_np, vol_stats, _zs, _meta, self.dev, self.amp_dtype,
                        slice_stride=self.slice_stride, tile_batch=tb, use_tta=use_tta_long, stride_xy_override=stride_long_xy,
                    ),
                )
            view_preds.append(vp)
            print(f"[v9-hetero6] View {tag} ({plane}) done in {time.perf_counter() - tv:.1f}s", flush=True)

        def _static_fuse() -> np.ndarray:
            wts = self.static_weights_by_anat[region_code] if (self.static_weights_by_anat and region_code in self.static_weights_by_anat) else self.static_weights
            acc = np.zeros_like(view_preds[0], dtype=np.float32)
            for w, vp in zip(wts, view_preds):
                acc += float(w) * vp
            return acc

        tf = time.perf_counter()
        if self.refiners:
            try:
                cb_w2 = np.clip((cb_hu - HU_MIN) / HU_RANGE, 0.0, 1.0).astype(np.float32) * mk_np
                cb_w1 = np.clip((cb_hu + 1024.0) / WIN1_RANGE, 0.0, 1.0).astype(np.float32) * mk_np
                pred01 = self._run_refiners(view_preds, cb_w1, cb_w2, mk_np, region_oh)
                del cb_w1, cb_w2
            except Exception as exc:
                print(f"[v9-hetero6] WARNING: AnatGate-3DRefiner failed ({exc}); falling back to static 6-view fusion", flush=True)
                if self.dev.type == "cuda":
                    torch.cuda.empty_cache()
                pred01 = _static_fuse()
            print(f"[v9-hetero6] Fusion done in {time.perf_counter() - tf:.1f}s", flush=True)
        else:
            pred01 = _static_fuse()

        del view_preds, cb_hu
        gc.collect()
        pred_hu = np.where(mk_np > 0.5, pred01 * HU_RANGE + HU_MIN, HU_MIN)
        del pred01, mk_np
        pred_hu = np.clip(np.nan_to_num(pred_hu, nan=HU_MIN, posinf=HU_MAX, neginf=HU_MIN), HU_MIN, HU_MAX).astype(np.float32)
        print(f"[v9-hetero6] Case total={time.perf_counter() - t0:.1f}s range=[{pred_hu.min():.1f}, {pred_hu.max():.1f}]", flush=True)
        out = sitk.GetImageFromArray(pred_hu)
        out.CopyInformation(image)
        return out

    @torch.no_grad()
    def run(self, image: sitk.Image, mask: sitk.Image, region: object = "") -> sitk.Image:
        mask = self._align_mask_to_image(image, mask)
        raw_arr = sitk.GetArrayFromImage(image).astype(np.float32)
        if not np.all(np.isfinite(raw_arr)):
            n_bad = int((~np.isfinite(raw_arr)).sum())
            print(f"[v9-hetero6] WARNING: sanitized {n_bad} non-finite voxels before spacing check", flush=True)
            clean_im = sitk.GetImageFromArray(np.nan_to_num(raw_arr, nan=HU_MIN, posinf=HU_MAX, neginf=HU_MIN))
            clean_im.CopyInformation(image)
            image = clean_im
        del raw_arr

        target_spacing = (1.0, 1.0, 3.0)
        orig_spacing = tuple(float(x) for x in image.GetSpacing())
        if any((not np.isfinite(s)) or s <= 0.0 for s in orig_spacing) or np.allclose(orig_spacing, target_spacing, atol=1e-2):
            return self._run_native(image, mask, region)

        orig_size, orig_origin, orig_direction = image.GetSize(), image.GetOrigin(), image.GetDirection()
        new_size = [max(1, int(round(orig_size[i] * orig_spacing[i] / target_spacing[i]))) for i in range(3)]
        print(f"[spacing-adapt] Resampling {orig_spacing} {orig_size} -> {target_spacing} {tuple(new_size)}", flush=True)
        res_img = sitk.Resample(sitk.Cast(image, sitk.sitkFloat32), new_size, sitk.Transform(), sitk.sitkLinear, orig_origin, target_spacing, orig_direction, HU_MIN, sitk.sitkFloat32)
        res_msk = sitk.Resample(sitk.Cast(mask, sitk.sitkUInt8), new_size, sitk.Transform(), sitk.sitkNearestNeighbor, orig_origin, target_spacing, orig_direction, 0, sitk.sitkUInt8)
        pred_res = self._run_native(res_img, res_msk, region)
        pred_back = sitk.Resample(pred_res, image, sitk.Transform(), sitk.sitkLinear, HU_MIN, sitk.sitkFloat32)
        orig_mk = sitk.GetArrayFromImage(mask) > 0
        pred_arr = np.nan_to_num(sitk.GetArrayFromImage(pred_back).astype(np.float32), nan=HU_MIN, posinf=HU_MAX, neginf=HU_MIN)
        out = sitk.GetImageFromArray(np.clip(np.where(orig_mk, pred_arr, HU_MIN), HU_MIN, HU_MAX).astype(np.float32))
        out.CopyInformation(image)
        return out
