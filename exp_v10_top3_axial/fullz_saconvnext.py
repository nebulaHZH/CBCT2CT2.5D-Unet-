# -*- coding: utf-8 -*-
"""fullz_saconvnext.py — Full-Volume-Aware Scale-Anchored ConvNeXt-2.5D (FullZ-SA-ConvNeXt-2.5D).

Strictly ZERO 3D convolutions! Preserves 100% of SA-ConvNeXt-2.5D weights (exact warm-start
from exp92_saconvnext_axial/best.pt with strict=False, exact identity at step 0 via zero-init
residual gates), while breaking the two walls of standard 5-slice 2.5D:
  1. CrossSliceZMixBlock at stages 2 (stride 8), 3 (stride 16), 4 (stride 32):
     - Local factorized depthwise+pointwise 1D-Z Conv (k=5) across every (h, w)
     - Global Full-Volume Z-Attention (stages 3, 4) over pooled (4x4) spatial tokens with
       continuous relative Z-coordinate embedding, spanning ALL D=49..115 slices at inference!
  2. Zero-init RegionSpacingFiLM at stages 3, 4 conditioning on [sx-1, sy-1, (sz-3)/3, AB, HN, TH].
  3. Gradient checkpointing support for D_slab=8 at full-FOV 512x512 inside 16 GB VRAM.
  4. Full-volume streaming inference (predict_fullz_volume) using torch.float16 AMP + fp32 fallback.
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
from torch.utils.checkpoint import checkpoint as _ckpt

from sa_convnext_25d import SAConvNeXtUNetPP

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN
WIN1_RANGE = 2524.0


class CrossSliceZMixBlock(nn.Module):
    """Factorized 1D-Z cross-slice mixer (ZERO 3D convolutions!).

    Input: (B * D, C, H, W). When D <= 1, returns input unchanged.
    Zero-initialized residual gate ensures exact 2D identity at warm-start step 0.
    """

    def __init__(self, channels: int, use_global_attn: bool = False, num_heads: int = 4, pool_grid: int = 4, kernel_z: int = 5):
        super().__init__()
        self.channels = int(channels)
        self.use_global_attn = bool(use_global_attn)
        self.pool_grid = int(pool_grid)

        # Local 1D-Z branch (depthwise + pointwise along Z at every spatial position)
        self.norm_local = nn.GroupNorm(min(32, max(1, channels // 8)), channels)
        self.dw_z = nn.Conv1d(channels, channels, kernel_size=kernel_z, padding=kernel_z // 2, groups=channels, bias=False)
        self.pw_z = nn.Conv1d(channels, channels, kernel_size=1, bias=True)

        if self.use_global_attn:
            self.norm_g = nn.LayerNorm(channels)
            self.zpos_mlp = nn.Sequential(nn.Linear(2, channels), nn.SiLU(), nn.Linear(channels, channels))
            # Pick largest head count <= num_heads dividing channels
            nh = num_heads
            while nh > 1 and channels % nh != 0:
                nh -= 1
            self.attn = nn.MultiheadAttention(channels, num_heads=nh, dropout=0.0, batch_first=True)
            self.g_proj = nn.Conv2d(channels, channels, 1, bias=True)
            self.g_alpha = nn.Parameter(torch.tensor(0.5))

        # Zero-init residual scale -> exact identity over 2D SA-ConvNeXt at step 0
        self.z_gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor, slab_d: int) -> torch.Tensor:
        if slab_d <= 1:
            return x
        bd, c, h, w = x.shape
        if bd % slab_d != 0:
            raise ValueError(f"Batch*D={bd} not divisible by slab_d={slab_d}")
        b = bd // slab_d

        # Local 1D-Z conv: (B*D, C, H, W) -> (B*H*W, C, D)
        xl = self.norm_local(x)
        xl_z = xl.view(b, slab_d, c, h, w).permute(0, 3, 4, 2, 1).contiguous().view(b * h * w, c, slab_d)
        yl_z = self.pw_z(F.silu(self.dw_z(xl_z)))
        y = yl_z.view(b, h, w, c, slab_d).permute(0, 4, 3, 1, 2).contiguous().view(bd, c, h, w)

        # Global Full-Volume Z-Attention on pooled (G, G) tokens across ALL D slices
        if self.use_global_attn:
            g = self.pool_grid
            pg = (min(g, h), min(g, w))
            xp = F.adaptive_avg_pool2d(x, pg)  # (B*D, C, gh, gw)
            gh, gw = pg
            # (B, D, C, gh, gw) -> (B*gh*gw, D, C)
            tok = xp.view(b, slab_d, c, gh, gw).permute(0, 3, 4, 1, 2).contiguous().view(b * gh * gw, slab_d, c)
            # Continuous relative Z coordinate [z/(D-1), sin(pi*z/(D-1))] -> arbitrary D generalization!
            z_lin = torch.linspace(0.0, 1.0, slab_d, device=x.device, dtype=x.dtype)
            z_feat = torch.stack([z_lin * 2.0 - 1.0, torch.sin(np.pi * z_lin)], dim=-1)  # (D, 2)
            z_emb = self.zpos_mlp(z_feat).unsqueeze(0)  # (1, D, C)
            tok_n = self.norm_g(tok) + z_emb
            # Chunk attention if B*gh*gw is huge; usually <= 16*16=256 so single shot is tiny
            attn_out, _ = self.attn(tok_n, tok_n, tok_n, need_weights=False)
            # (B*gh*gw, D, C) -> (B*D, C, gh, gw)
            yg = attn_out.view(b, gh, gw, slab_d, c).permute(0, 3, 4, 1, 2).contiguous().view(bd, c, gh, gw)
            if (gh, gw) != (h, w):
                yg = F.interpolate(yg, size=(h, w), mode="bilinear", align_corners=False)
            y = y + self.g_alpha.to(y.dtype) * self.g_proj(yg)

        return x + self.z_gamma.to(x.dtype) * y


class RegionSpacingFiLM(nn.Module):
    """Zero-init FiLM conditioning on [sx-1, sy-1, (sz-3)/3, AB, HN, TH]."""

    def __init__(self, cond_dim: int, channels: int, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, channels * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor]) -> torch.Tensor:
        if cond is None:
            return x
        gb = self.mlp(cond.to(x.dtype))
        g, b = torch.chunk(gb, 2, dim=1)
        g = (0.25 * torch.tanh(g)).unsqueeze(-1).unsqueeze(-1)
        b = (0.25 * torch.tanh(b)).unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + g) + b


class FullZ_SAConvNeXtUNetPP(SAConvNeXtUNetPP):
    """SA-ConvNeXt-2.5D upgraded with CrossSliceZMixBlock (stages 2, 3, 4) & RegionSpacingFiLM (3, 4)."""

    def __init__(
        self,
        in_channels: int = 10,
        out_channels: int = 3,
        backbone: str = "convnext_small.fb_in22k_ft_in1k_384",
        dch: tuple[int, ...] = (64, 96, 160, 288, 512),
        n_windows: int = 2,
        pretrained: bool = True,
        deep_sup: bool = True,
        use_fullz: bool = True,
        use_cond: bool = True,
        grad_checkpoint: bool = False,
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
        self.backbone_name = str(backbone)
        self.use_fullz = bool(use_fullz)
        self.use_cond = bool(use_cond)
        self.grad_checkpoint = bool(grad_checkpoint)

        if self.use_fullz:
            self.z_mix = nn.ModuleDict({
                "2": CrossSliceZMixBlock(self.dch[2], use_global_attn=False, kernel_z=5),
                "3": CrossSliceZMixBlock(self.dch[3], use_global_attn=True, num_heads=4, pool_grid=4, kernel_z=5),
                "4": CrossSliceZMixBlock(self.dch[4], use_global_attn=True, num_heads=8, pool_grid=4, kernel_z=5),
            })
        else:
            self.z_mix = nn.ModuleDict()

        if self.use_cond:
            self.cond_films = nn.ModuleDict({
                "3": RegionSpacingFiLM(6, self.dch[3]),
                "4": RegionSpacingFiLM(6, self.dch[4]),
            })
        else:
            self.cond_films = nn.ModuleDict()

    def _run_2d_encode(
        self,
        x: torch.Tensor,
        vol_stats: Optional[torch.Tensor],
        mask_stack: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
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
        if self.grad_checkpoint and self.training and x_full.requires_grad:
            bn_feats = _ckpt(self.anchor_pyr, x_full, use_reentrant=False)
            cnx_feats = _ckpt(self.encoder, x_full, use_reentrant=False)
        else:
            bn_feats = self.anchor_pyr(x_full)
            cnx_feats = self.encoder(x_full)

        anchored = [bn_feats[0]] + [self.scale_films[i](cnx_feats[i], bn_feats[i + 1]) for i in range(4)]
        nodes = []
        for i in range(self.N):
            node = self.proj[i](anchored[i])
            if str(i) in self.fft_blocks:
                node = self.fft_blocks[str(i)](node)
            nodes.append(node)
        return x_full, nodes

    def _run_2d_decode(
        self,
        nodes0: List[torch.Tensor],
        x_full: torch.Tensor,
        hw: Tuple[int, int],
        return_aux: bool = False,
    ):
        h, w = hw
        x_nodes: Dict[Tuple[int, int], torch.Tensor] = {(i, 0): nodes0[i] for i in range(self.N)}
        use_gc = self.grad_checkpoint and self.training and nodes0[0].requires_grad
        for j in range(1, self.N):
            for i in range(0, self.N - j):
                parts = [x_nodes[(i, k)] for k in range(j)]
                up = F.interpolate(x_nodes[(i + 1, j - 1)], size=x_nodes[(i, 0)].shape[-2:], mode="bilinear", align_corners=False)
                parts.append(up)
                cat = torch.cat(parts, dim=1)
                blk = self.blocks[f"{i}_{j}"]
                x_nodes[(i, j)] = _ckpt(blk, cat, use_reentrant=False) if use_gc else blk(cat)

        dec_feat = torch.cat([x_nodes[(0, j)] for j in range(self.N)], dim=1)
        dec_up = F.interpolate(dec_feat, size=(h, w), mode="bilinear", align_corners=False)
        cat_f = torch.cat([dec_up, self.in_proj(x_full)], dim=1)
        full_feat = _ckpt(self.fullres_block, cat_f, use_reentrant=False) if use_gc else self.fullres_block(cat_f)
        out = self.head(full_feat)
        if return_aux and self.deep_sup:
            aux = [
                self.aux_heads[j](F.interpolate(x_nodes[(0, j)], size=(h, w), mode="bilinear", align_corners=False))
                for j in range(self.N)
            ]
            return out, aux
        return out

    def forward(
        self,
        x: torch.Tensor,
        vol_stats: Optional[torch.Tensor] = None,
        mask_stack: Optional[torch.Tensor] = None,
        cond: Optional[torch.Tensor] = None,
        slab_d: int = 1,
        return_aux: bool = False,
    ):
        hw = x.shape[-2:]
        x_full, nodes = self._run_2d_encode(x, vol_stats, mask_stack)
        for i in range(self.N):
            si = str(i)
            if si in self.cond_films and cond is not None:
                nodes[i] = self.cond_films[si](nodes[i], cond)
            if si in self.z_mix and slab_d > 1:
                nodes[i] = self.z_mix[si](nodes[i], slab_d=slab_d)
        return self._run_2d_decode(nodes, x_full, hw, return_aux=return_aux)


def make_cond_vec(spacing: Tuple[float, float, float] = (1.0, 1.0, 3.0), anatomy: str = "") -> np.ndarray:
    sx, sy, sz = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
    a = str(anatomy).strip().upper()
    return np.array([
        np.clip(sx - 1.0, -0.5, 1.0),
        np.clip(sy - 1.0, -0.5, 1.0),
        np.clip((sz - 3.0) / 3.0, -0.8, 1.0),
        1.0 if a == "AB" else 0.0,
        1.0 if a == "HN" else 0.0,
        1.0 if a == "TH" else 0.0,
    ], dtype=np.float32)


def _tight_mult32_hw(h: int, w: int, max_xy: int = 512, min_xy: int = 256) -> Tuple[int, int]:
    """Tightest multiple-of-32 canvas fitting (h, w) up to max_xy — eliminates zero-pad GroupNorm drift!"""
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
def _infer_full_slab_on_canvas(
    net: FullZ_SAConvNeXtUNetPP,
    cb_w1: np.ndarray,
    cb_w2: np.ndarray,
    mk_c: np.ndarray,
    vs_t: torch.Tensor,
    cond_t: torch.Tensor,
    z_list: List[int],
    y0: int,
    x0: int,
    Ph: int,
    Pw: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    chunk: int = 4,
    use_tta: bool = True,
) -> np.ndarray:
    """Runs streaming full-volume encode -> whole-patient Z-mix -> chunked decode.
    Returns (len(z_list), 3, Ph, Pw) float32 in [0, 1].
    """
    D = len(z_list)
    D_tot = cb_w2.shape[0]
    use_amp = (device.type == "cuda") and (amp_dtype != torch.float32)

    def _run_pass(flip: bool, force_fp32: bool) -> np.ndarray:
        en_amp = use_amp and (not force_fp32)
        node_cpu: List[List[torch.Tensor]] = [[] for _ in range(net.N)]
        xfull_cpu: List[torch.Tensor] = []
        # 1. Encode all D slices in chunks (keeps GPU peak VRAM tiny!)
        for s0 in range(0, D, chunk):
            s1 = min(D, s0 + chunk)
            bx, bm = [], []
            for zc in z_list[s0:s1]:
                z_idxs = [max(0, min(D_tot - 1, zz)) for zz in range(zc - 2, zc + 3)]
                sw1 = cb_w1[z_idxs, y0:y0+Ph, x0:x0+Pw]
                sw2 = cb_w2[z_idxs, y0:y0+Ph, x0:x0+Pw]
                smk = mk_c[z_idxs, y0:y0+Ph, x0:x0+Pw]
                tx = torch.from_numpy(np.concatenate([sw1, sw2], axis=0))
                tm = torch.from_numpy(np.concatenate([smk, smk], axis=0))
                if flip:
                    tx = tx.flip(-1)
                    tm = tm.flip(-1)
                bx.append(tx)
                bm.append(tm)
            xb = torch.stack(bx, 0).to(device, non_blocking=True)
            mb = torch.stack(bm, 0).to(device, non_blocking=True)
            vsb = vs_t.expand(xb.shape[0], -1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=en_amp):
                xf, nds = net._run_2d_encode(xb, vsb, mb)
            # Store low-res nodes 2,3,4 on GPU for instant Z-mix; high-res xf, 0, 1 on CPU fp16
            xfull_cpu.append(xf.to("cpu", dtype=torch.float16 if en_amp else torch.float32))
            for i in range(net.N):
                if i <= 1:
                    node_cpu[i].append(nds[i].to("cpu", dtype=torch.float16 if en_amp else torch.float32))
                else:
                    node_cpu[i].append(nds[i].to(dtype=torch.float16 if en_amp else torch.float32))

        # 2. Whole-patient cross-slice Z-mix + Region/Spacing FiLM across ALL D slices!
        cond_all = cond_t.expand(D, -1)
        nds_all: Dict[int, torch.Tensor] = {}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=en_amp):
            for i in range(2, net.N):
                nt = torch.cat(node_cpu[i], dim=0)
                si = str(i)
                if si in net.cond_films:
                    nt = net.cond_films[si](nt, cond_all)
                if si in net.z_mix and D > 1:
                    nt = net.z_mix[si](nt, slab_d=D)
                nds_all[i] = nt
        n0_all = torch.cat(node_cpu[0], dim=0)
        n1_all = torch.cat(node_cpu[1], dim=0)
        xf_all = torch.cat(xfull_cpu, dim=0)

        # 3. Decode in chunks of `chunk` slices
        outs = []
        for s0 in range(0, D, chunk):
            s1 = min(D, s0 + chunk)
            c_nds = [
                n0_all[s0:s1].to(device),
                n1_all[s0:s1].to(device),
            ] + [nds_all[i][s0:s1] for i in range(2, net.N)]
            c_xf = xf_all[s0:s1].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=en_amp):
                p = torch.clamp(net._run_2d_decode(c_nds, c_xf, (Ph, Pw), return_aux=False).float(), 0.0, 1.0)
            if flip:
                p = p.flip(-1)
            outs.append(p.cpu().numpy())
        return np.concatenate(outs, axis=0)

    out = _run_pass(flip=False, force_fp32=False)
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(_run_pass(flip=False, force_fp32=True), nan=0.0, posinf=1.0, neginf=0.0)
    if use_tta:
        out_f = _run_pass(flip=True, force_fp32=False)
        if not np.all(np.isfinite(out_f)):
            out_f = np.nan_to_num(_run_pass(flip=True, force_fp32=True), nan=0.0, posinf=1.0, neginf=0.0)
        out = 0.5 * (out + out_f)
    return out


@torch.no_grad()
def predict_fullz_volume(
    net: FullZ_SAConvNeXtUNetPP,
    cb_hu: np.ndarray,
    mk_np: np.ndarray,
    device: torch.device,
    patch_xy: int = 512,
    stride_xy: int = 256,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 3.0),
    anatomy: str = "",
    amp_dtype: torch.dtype = torch.float16,
    chunk: int = 4,
    use_tta: bool = True,
    tight_full_fov: bool = True,
) -> np.ndarray:
    """Returns predicted HU volume float32 clipped to [-1024, 3071]."""
    net.eval()
    D, H, W = cb_hu.shape
    az = [z for z in range(D) if np.any(mk_np[z] > 0.5)]
    if not az:
        return np.full((D, H, W), HU_MIN, dtype=np.float32)
    z_lo, z_hi = max(0, az[0] - 1), min(D - 1, az[-1] + 1)
    z_list = list(range(z_lo, z_hi + 1))

    # Tight mult-32 full-FOV single pass when volume fits inside patch_xy (773/774 cases!)
    P = int(patch_xy)
    if tight_full_fov and H <= P and W <= P:
        Ph, Pw = _tight_mult32_hw(H, W, max_xy=P, min_xy=256)
    else:
        Ph, Pw = P, P
    cb_pad, pt, pl = _pad_to_min_hw(cb_hu, Ph, Pw, HU_MIN)
    mk_pad, _, _ = _pad_to_min_hw(mk_np, Ph, Pw, 0.0)
    _, Hp, Wp = cb_pad.shape
    cb_w2 = np.clip((cb_pad - HU_MIN) / HU_RANGE, 0.0, 1.0).astype(np.float32) * mk_pad
    cb_w1 = np.clip(cb_w2 * (HU_RANGE / WIN1_RANGE), 0.0, 1.0).astype(np.float32) * mk_pad
    vs_t = torch.from_numpy(_compute_stats9(cb_hu, mk_np)).float().to(device).unsqueeze(0)
    cond_t = torch.from_numpy(make_cond_vec(spacing, anatomy)).float().to(device).unsqueeze(0)

    ys, xs = _tile_starts(Hp, Ph, stride_xy), _tile_starts(Wp, Pw, stride_xy)
    single_tile = (len(ys) == 1 and len(xs) == 1)
    if single_tile:
        blend_w = np.ones((Ph, Pw), dtype=np.float32)
    else:
        ch = np.clip(np.hanning(Ph + 2)[1:-1], 0.05, 1.0).astype(np.float32)
        cw = np.clip(np.hanning(Pw + 2)[1:-1], 0.05, 1.0).astype(np.float32)
        blend_w = np.outer(ch, cw).astype(np.float32)

    pred_acc = np.zeros((D, Hp, Wp), dtype=np.float32)
    wt_acc = np.zeros((D, Hp, Wp), dtype=np.float32)
    z_wts = (0.25, 0.50, 0.25)

    for y0 in ys:
        for x0 in xs:
            if not np.any(mk_pad[z_lo:z_hi+1, y0:y0+Ph, x0:x0+Pw] > 0.5):
                continue
            p_slab = _infer_full_slab_on_canvas(
                net, cb_w1, cb_w2, mk_pad, vs_t, cond_t, z_list, y0, x0, Ph, Pw, device,
                amp_dtype=amp_dtype, chunk=chunk, use_tta=use_tta,
            )
            for idx, zc in enumerate(z_list):
                for ki, dz in enumerate((-1, 0, 1)):
                    zt = zc + dz
                    if 0 <= zt < D:
                        zw = z_wts[ki] * blend_w
                        pred_acc[zt, y0:y0+Ph, x0:x0+Pw] += p_slab[idx, ki] * zw
                        wt_acc[zt, y0:y0+Ph, x0:x0+Pw] += zw

    pred01 = (pred_acc / np.maximum(wt_acc, 1e-6))[:, pt:pt+H, pl:pl+W]
    pred_hu = np.where(mk_np > 0.5, pred01 * HU_RANGE + HU_MIN, HU_MIN)
    return np.clip(np.nan_to_num(pred_hu, nan=HU_MIN, posinf=HU_MAX, neginf=HU_MIN), HU_MIN, HU_MAX).astype(np.float32)
