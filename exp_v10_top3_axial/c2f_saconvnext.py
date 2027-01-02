# -*- coding: utf-8 -*-
"""c2f_saconvnext.py — Physics-Decomposed Coarse-to-Fine Single-Axial 2.5D (C2F-SA-ConvNeXt-2.5D).

Combines:
  - Whole-body 3D global physics prior from Coarse3D-PhysNet (64x128x128, < 0.1s/case)
    -> fixes 2.5D blind spot on Lung/Fat/Soft/Air scatter & cranio-caudal height!
  - Full-resolution SA-ConvNeXt-2.5D (exact exp92 warm-start, strict=False!)
    -> preserves sharp cortical bone & organ boundaries at native 1x1x3 mm!
  - Zero-init multi-scale prior injection + pixel-wise spatial fusion gate:
    out = (1 - w_c) * out_25d + w_c * p_coarse_3 + 0.15 * tanh(delta)
"""
from __future__ import annotations

import math
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "exp_v9_rank6") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v9_rank6"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sa_convnext_25d import SAConvNeXtUNetPP

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN
WIN1_RANGE = 2524.0


class C2F_SAConvNeXtUNetPP(SAConvNeXtUNetPP):
    """SA-ConvNeXt-2.5D upgraded with zero-init multi-scale Coarse3D prior injection."""

    def __init__(
        self,
        in_channels: int = 10,
        out_channels: int = 3,
        coarse_ch: int = 5,
        backbone: str = "convnext_small.fb_in22k_ft_in1k_384",
        dch: tuple[int, ...] = (64, 96, 160, 288, 512),
        n_windows: int = 2,
        pretrained: bool = True,
        deep_sup: bool = True,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            backbone=backbone,
            dch=dch,
            n_windows=n_windows,
            pretrained=pretrained,
            deep_sup=deep_sup,
        )
        self.coarse_ch = int(coarse_ch)
        bn_c0 = 48
        cnx_c0 = self.encoder.feature_info.channels()[0]  # 96

        # Zero-init multi-scale prior injections (exact identity over exp92 at step 0!)
        self.coarse_bn_stem = nn.Sequential(
            nn.Conv2d(self.coarse_ch, bn_c0, 3, stride=2, padding=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(bn_c0, bn_c0, 1, bias=True),
        )
        nn.init.zeros_(self.coarse_bn_stem[-1].weight)
        nn.init.zeros_(self.coarse_bn_stem[-1].bias)

        self.coarse_enc_stem = nn.Conv2d(self.coarse_ch, cnx_c0, 4, stride=4, bias=True)
        nn.init.zeros_(self.coarse_enc_stem.weight)
        nn.init.zeros_(self.coarse_enc_stem.bias)

        self.coarse_fullres = nn.Conv2d(self.coarse_ch, 32, 3, padding=1, bias=True)
        nn.init.zeros_(self.coarse_fullres.weight)
        nn.init.zeros_(self.coarse_fullres.bias)

        # Pixel-wise spatial fusion gate: trusts 3D prior in smooth scatter/lung regions, 2.5D on sharp edges!
        self.coarse_gate = nn.Sequential(
            nn.Conv2d(self.dch[0] + 3, 24, 3, padding=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, out_channels * 2, 1, bias=True),
        )
        nn.init.zeros_(self.coarse_gate[-1].weight)
        with torch.no_grad():
            self.coarse_gate[-1].bias[:out_channels].fill_(-4.0)  # sigmoid(-4) = 0.018 at step 0
            self.coarse_gate[-1].bias[out_channels:].zero_()

    def forward(
        self,
        x: torch.Tensor,
        p_coarse: Optional[torch.Tensor] = None,
        vol_stats: Optional[torch.Tensor] = None,
        mask_stack: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        coarse_valid: Optional[torch.Tensor] = None,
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
        bn_feats = list(self.anchor_pyr(x_full))   # [s2, s4, s8, s16, s32]
        cnx_feats = list(self.encoder(x_full))     # [s4, s8, s16, s32]

        has_c = p_coarse is not None
        if has_c:
            pc = p_coarse.to(x_full.dtype)
            bn_feats[0] = bn_feats[0] + self.coarse_bn_stem(pc)
            cnx_feats[0] = cnx_feats[0] + self.coarse_enc_stem(pc)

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
        ip = self.in_proj(x_full)
        if has_c:
            ip = ip + self.coarse_fullres(pc)
        full_feat = self.fullres_block(torch.cat([dec_up, ip], dim=1))
        out_25d = self.head(full_feat)

        if has_c:
            pc3 = pc[:, 1:4]
            gd = self.coarse_gate(torch.cat([full_feat, pc3], dim=1))
            g_raw, delta = torch.chunk(gd, 2, dim=1)
            w_c = torch.sigmoid(g_raw)
            if coarse_valid is not None:
                cv = coarse_valid.to(w_c.dtype).view(-1, 1, 1, 1)
                w_c = w_c * cv
                delta = delta * cv
            out = (1.0 - w_c) * out_25d + w_c * pc3 + 0.15 * torch.tanh(delta)
        else:
            out = out_25d

        if return_aux and self.deep_sup:
            aux = [
                self.aux_heads[j](F.interpolate(x_nodes[(0, j)], size=(h, w), mode="bilinear", align_corners=False))
                for j in range(self.N)
            ]
            return out, aux
        return out


def _tight_mult32_hw(h: int, w: int, max_xy: int = 512, min_xy: int = 256) -> Tuple[int, int]:
    hp = min(int(max_xy), max(int(min_xy), int(math.ceil(h / 32.0)) * 32))
    wp = min(int(max_xy), max(int(min_xy), int(math.ceil(w / 32.0)) * 32))
    return hp, wp


def _pad_to_min_hw(arr: np.ndarray, min_h: int, min_w: int, pad_val: float) -> Tuple[np.ndarray, int, int]:
    _, H, W = arr.shape
    ph, pw = max(0, min_h - H), max(0, min_w - W)
    if ph == 0 and pw == 0:
        return arr, 0, 0
    pt, pl = ph // 2, pw // 2
    return np.pad(arr, ((0, 0), (pt, ph - pt), (pl, pw - pl)), mode="constant", constant_values=pad_val), pt, pl


def _tile_starts(length: int, patch: int, stride: int) -> List[int]:
    if length <= patch:
        return [0]
    st = list(range(0, length - patch + 1, stride))
    if st[-1] != length - patch:
        st.append(length - patch)
    return st


def _compute_stats9(cb_hu: np.ndarray, mk: np.ndarray) -> np.ndarray:
    b = mk > 0.5
    if not np.any(b):
        return np.zeros((9,), dtype=np.float32)
    vals = np.clip((np.nan_to_num(cb_hu[b], nan=HU_MIN) - HU_MIN) / HU_RANGE, 0.0, 1.0).astype(np.float32)
    if vals.size < 16:
        return np.zeros((9,), dtype=np.float32)
    qs = np.percentile(vals, [5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0]).astype(np.float32)
    return np.concatenate([qs, [np.float32(vals.mean()), np.float32(vals.std())]]).astype(np.float32)


@torch.no_grad()
def predict_c2f_volume(
    net: C2F_SAConvNeXtUNetPP,
    cb_hu: np.ndarray,
    p_coarse_native01: np.ndarray,
    mk_np: np.ndarray,
    device: torch.device,
    mode: str = "tight",  # "tight" (~8s/case full-FOV) or "tile384"
    tile_batch: int = 8,
    amp_dtype: torch.dtype = torch.float16,
    use_tta: bool = True,
) -> np.ndarray:
    """Single-axial C2F inference returning HU float32 clipped to [-1024, 3071]."""
    net.eval()
    D, H, W = cb_hu.shape
    az = [z for z in range(D) if np.any(mk_np[z] > 0.5)]
    if not az:
        return np.full((D, H, W), HU_MIN, dtype=np.float32)

    if mode == "tight" and H <= 512 and W <= 512:
        Ph, Pw = _tight_mult32_hw(H, W, max_xy=512, min_xy=256)
        single_tile = True
        tb = min(tile_batch, 4)
    else:
        Ph, Pw = 384, 384
        single_tile = False
        tb = tile_batch

    cb_pad, pt, pl = _pad_to_min_hw(cb_hu, Ph, Pw, HU_MIN)
    pc_pad, _, _ = _pad_to_min_hw(p_coarse_native01, Ph, Pw, 0.0)
    mk_pad, _, _ = _pad_to_min_hw(mk_np, Ph, Pw, 0.0)
    _, Hp, Wp = cb_pad.shape
    cb_w2 = np.clip((cb_pad - HU_MIN) / HU_RANGE, 0.0, 1.0).astype(np.float32) * mk_pad
    cb_w1 = np.clip(cb_w2 * (HU_RANGE / WIN1_RANGE), 0.0, 1.0).astype(np.float32) * mk_pad
    pc_pad = np.clip(pc_pad, 0.0, 1.0).astype(np.float32) * mk_pad
    vs_t = torch.from_numpy(_compute_stats9(cb_hu, mk_np)).float().to(device).unsqueeze(0)

    ys = [0] if single_tile else _tile_starts(Hp, Ph, 192)
    xs = [0] if single_tile else _tile_starts(Wp, Pw, 192)
    if single_tile:
        blend_w = np.ones((Ph, Pw), dtype=np.float32)
    else:
        ch = np.clip(np.hanning(Ph + 2)[1:-1], 0.05, 1.0).astype(np.float32)
        cw = np.clip(np.hanning(Pw + 2)[1:-1], 0.05, 1.0).astype(np.float32)
        blend_w = np.outer(ch, cw).astype(np.float32)

    pred_acc = np.zeros((D, Hp, Wp), dtype=np.float32)
    wt_acc = np.zeros((D, Hp, Wp), dtype=np.float32)
    z_wts = (0.25, 0.50, 0.25)
    use_amp = (device.type == "cuda") and (amp_dtype != torch.float32)
    bx, bc, bm, coords = [], [], [], []

    def _flush():
        if not bx:
            return
        xb = torch.stack(bx, 0).to(device, non_blocking=True)
        pcb = torch.stack(bc, 0).to(device, non_blocking=True)
        mb = torch.stack(bm, 0).to(device, non_blocking=True)
        vsb = vs_t.expand(xb.shape[0], -1)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            p = torch.clamp(net(xb, p_coarse=pcb, vol_stats=vsb, mask_stack=mb).float(), 0.0, 1.0)
            if use_tta:
                pf = torch.clamp(net(xb.flip(-1), p_coarse=pcb.flip(-1), vol_stats=vsb, mask_stack=mb.flip(-1)).float(), 0.0, 1.0)
                p = 0.5 * (p + pf.flip(-1))
        if not torch.isfinite(p).all():
            with torch.amp.autocast("cuda", enabled=False):
                p = torch.clamp(net(xb.float(), p_coarse=pcb.float(), vol_stats=vsb.float(), mask_stack=mb.float()).float(), 0.0, 1.0)
                if use_tta:
                    pf = torch.clamp(net(xb.float().flip(-1), p_coarse=pcb.float().flip(-1), vol_stats=vsb.float(), mask_stack=mb.float().flip(-1)).float(), 0.0, 1.0)
                    p = 0.5 * (p + pf.flip(-1))
            p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
        p_np = p.cpu().numpy()
        for out_p, (zc, y0, x0) in zip(p_np, coords):
            for ki, dz in enumerate((-1, 0, 1)):
                zt = zc + dz
                if 0 <= zt < D:
                    zw = z_wts[ki] * blend_w
                    pred_acc[zt, y0:y0+Ph, x0:x0+Pw] += out_p[ki] * zw
                    wt_acc[zt, y0:y0+Ph, x0:x0+Pw] += zw
        bx.clear(); bc.clear(); bm.clear(); coords.clear()

    for zc in range(max(0, az[0] - 1), min(D - 1, az[-1] + 1) + 1):
        z_idxs = [max(0, min(D - 1, zz)) for zz in range(zc - 2, zc + 3)]
        sw1, sw2, spc, smk = cb_w1[z_idxs], cb_w2[z_idxs], pc_pad[z_idxs], mk_pad[z_idxs]
        for y0 in ys:
            for x0 in xs:
                if not np.any(smk[:, y0:y0+Ph, x0:x0+Pw] > 0.5):
                    continue
                bx.append(torch.from_numpy(np.concatenate([sw1[:, y0:y0+Ph, x0:x0+Pw], sw2[:, y0:y0+Ph, x0:x0+Pw]], axis=0)))
                bc.append(torch.from_numpy(spc[:, y0:y0+Ph, x0:x0+Pw]))
                msl = torch.from_numpy(smk[:, y0:y0+Ph, x0:x0+Pw])
                bm.append(torch.cat([msl, msl], dim=0))
                coords.append((zc, y0, x0))
                if len(bx) >= tb:
                    _flush()
    _flush()
    pred01 = (pred_acc / np.maximum(wt_acc, 1e-6))[:, pt:pt+H, pl:pl+W]
    pred_hu = np.where(mk_np > 0.5, pred01 * HU_RANGE + HU_MIN, HU_MIN)
    return np.clip(np.nan_to_num(pred_hu, nan=HU_MIN, posinf=HU_MAX, neginf=HU_MIN), HU_MIN, HU_MAX).astype(np.float32)
