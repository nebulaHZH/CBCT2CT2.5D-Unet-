# -*- coding: utf-8 -*-
"""losses_v10.py — Misalignment-Aware MAP-Shift L1, 3D Slab Z-Grad, & Hard-OAR Balanced Boundary Loss.

All loss computations run strictly in float32 for numerical stability under bfloat16/float16 AMP.
Zero inference overhead!
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _sobel_mag_2d(x: torch.Tensor) -> torch.Tensor:
    kx = x.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def map_shift_l1_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    cb_w2: torch.Tensor,
    mk: torch.Tensor,
    win_ncc: int = 7,
    min_align_w: float = 0.25,
) -> torch.Tensor:
    """Misalignment-Aware Shift-L1 Loss (inspired by SynthRAD2025 #1 KoalAI MAP concept).

    Computes detached local Sobel-gradient NCC alignment confidence W_align between CBCT and CT:
      - Where CBCT & CT edges align (W_align -> 1.0): enforces crisp exact pixel L1.
      - Where 1-3 mm deformable residual shift exists (W_align -> min_align_w): relaxes 60% of the
        penalty to the minimum L1 across the 3x3 shifted GT neighborhood inside body mask, so
        the network does NOT blur boundaries to hedge registration errors!
    pred, gt, cb_w2, mk: (N, 1, H, W) float tensors in [0, 1].
    """
    with torch.amp.autocast("cuda", enabled=False):
        p = pred.float()
        g = gt.float()
        c = cb_w2.float()
        m = (mk.float() > 0.5).float()

        with torch.no_grad():
            gc = _sobel_mag_2d(c)
            gg = _sobel_mag_2d(g)
            pad = win_ncc // 2
            box = p.new_ones(1, 1, win_ncc, win_ncc) / float(win_ncc * win_ncc)
            mc = F.conv2d(m, box, padding=pad).clamp(min=1e-4)
            ma = F.conv2d(gc * m, box, padding=pad) / mc
            mb = F.conv2d(gg * m, box, padding=pad) / mc
            va = (F.conv2d(gc * gc * m, box, padding=pad) / mc - ma * ma).clamp(min=1e-6)
            vb = (F.conv2d(gg * gg * m, box, padding=pad) / mc - mb * mb).clamp(min=1e-6)
            cov = F.conv2d(gc * gg * m, box, padding=pad) / mc - ma * mb
            ncc = (cov / torch.sqrt(va * vb)).clamp(-1.0, 1.0)
            # Calibrated to measured dataset Sobel-GradNCC (0.125-0.311 on hard cases)
            w_align = torch.clamp((ncc - 0.05) / 0.50, 0.0, 1.0)
            w_align = min_align_w + (1.0 - min_align_w) * w_align

            # Build 3x3 shifted GT neighborhood & mask validity
            b, _, h, w = g.shape
            g_unf = F.unfold(g, kernel_size=3, padding=1).view(b, 9, h, w)
            m_unf = F.unfold(m, kernel_size=3, padding=1).view(b, 9, h, w)

        l1_exact = (p - g).abs()
        diff_nbr = (p - g_unf).abs() + (1.0 - m_unf) * 10.0  # forbid matching outside body
        l1_shift3 = diff_nbr.min(dim=1, keepdim=True).values
        l1_shift3 = torch.minimum(l1_shift3, l1_exact)

        per_pix = w_align * l1_exact + (1.0 - w_align) * (0.40 * l1_exact + 0.60 * l1_shift3)
        return (per_pix * m).sum() / m.sum().clamp(min=1.0)


def slab_zgrad_loss(pred_slab: torch.Tensor, gt_slab: torch.Tensor, mk_slab: torch.Tensor, slab_d: int) -> torch.Tensor:
    """Direct 3D finite difference loss along Z across contiguous slab slices!

    pred_slab, gt_slab, mk_slab: (B * D, 1, H, W) center-slice predictions in [0, 1].
    """
    if slab_d <= 1:
        return pred_slab.new_zeros(())
    with torch.amp.autocast("cuda", enabled=False):
        bd, c, h, w = pred_slab.shape
        b = bd // slab_d
        p = pred_slab.float().view(b, slab_d, c, h, w)
        g = gt_slab.float().view(b, slab_d, c, h, w)
        m = (mk_slab.float().view(b, slab_d, c, h, w) > 0.5).float()
        dz_p = p[:, 1:] - p[:, :-1]
        dz_g = g[:, 1:] - g[:, :-1]
        mz = m[:, 1:] * m[:, :-1]
        return ((dz_p - dz_g).abs() * mz).sum() / mz.sum().clamp(min=1.0)


def hard_oar_boundary_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    seg: torch.Tensor,
    mk: torch.Tensor,
    min_vox: int = 16,
    max_area_wt: float = 4.0,
) -> torch.Tensor:
    """Multi-scale (tight k=3 + halo k=7) organ boundary L1 with inverse-sqrt organ area weighting!

    Directly targets HD95 outliers on thin/small organs (ribs, aorta, trachea, clavicles, vertebrae)
    without letting huge organs (liver/lungs) dominate the boundary gradient.
    pred, gt, mk: (N, 1, H, W) float; seg: (N, 1, H, W) long compact class IDs.
    """
    with torch.amp.autocast("cuda", enabled=False):
        p, g, m = pred.float(), gt.float(), (mk.float() > 0.5).float()
        s_f = seg.float()

        # Tight inter-organ boundary (k=3) & wider halo (k=7)
        smax3 = F.max_pool2d(s_f, 3, stride=1, padding=1)
        smin3 = -F.max_pool2d(-s_f, 3, stride=1, padding=1)
        bnd3 = (smax3 != smin3).float() * m

        smax7 = F.max_pool2d(s_f, 7, stride=1, padding=3)
        smin7 = -F.max_pool2d(-s_f, 7, stride=1, padding=3)
        bnd7 = (smax7 != smin7).float() * m

        w_band = bnd3 + 0.35 * (bnd7 - bnd3).clamp(min=0.0)
        if float(w_band.sum().item()) < 16.0:
            return p.new_zeros(())

        # Per-slice inverse-sqrt organ area boost (capped [1.0, max_area_wt])
        area_wt = torch.ones_like(p)
        bsz = p.shape[0]
        ref_area = 2500.0  # ~50x50 px organ -> weight 1.0
        with torch.no_grad():
            for b in range(bsz):
                sb = seg[b, 0]
                mb = m[b, 0] > 0.5
                bb = w_band[b, 0] > 0.0
                active_ids = torch.unique(sb[bb])
                active_ids = active_ids[active_ids > 0]
                for cid in active_ids:
                    om = (sb == cid) & mb
                    cnt = float(om.sum().item())
                    if cnt >= min_vox:
                        wt = min(max_area_wt, max(1.0, (ref_area / cnt) ** 0.5))
                        # Dilate organ mask slightly by 1 px so boundary band inherits boost
                        om_dil = F.max_pool2d(om.float()[None, None], 3, stride=1, padding=1)[0, 0] > 0.5
                        area_wt[b, 0][om_dil & bb] = torch.maximum(area_wt[b, 0][om_dil & bb], area_wt.new_tensor(wt))

        w_tot = w_band * area_wt
        return ((p - g).abs() * w_tot).sum() / w_tot.sum().clamp(min=1.0)
