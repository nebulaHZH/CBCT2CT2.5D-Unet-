# -*- coding: utf-8 -*-
"""losses_v9.py — Differentiable Anatomical-Perceptual, Organ-Boundary, & OAR-Mean-HU losses.

All operations run in float32 for numerical stability under bfloat16/float16 AMP.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _compute_boundary_band_2d(seg: torch.Tensor, mk: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Compute binary morphological boundary band (dilate - erode) around non-zero organ ids.
    seg: (B, 1, H, W) int/long; mk: (B, 1, H, W) float.
    """
    fg = (seg > 0).float()
    pad = k // 2
    dil = F.max_pool2d(fg, kernel_size=k, stride=1, padding=pad)
    ero = -F.max_pool2d(-fg, kernel_size=k, stride=1, padding=pad)
    # Also detect inter-organ boundaries (where max neighbor id != min neighbor id inside fg)
    s_f = seg.float()
    s_max = F.max_pool2d(s_f, kernel_size=3, stride=1, padding=1)
    s_min = -F.max_pool2d(-s_f, kernel_size=3, stride=1, padding=1)
    inter = (s_max != s_min).float()
    return torch.clamp((dil - ero) + inter, 0.0, 1.0) * mk


def _compute_boundary_band_3d(seg: torch.Tensor, mk: torch.Tensor) -> torch.Tensor:
    """Anisotropic 3D organ boundary band matching ~1x1x3 mm spacing (1x5x5 window)."""
    s_f = seg.float()
    s_max = F.max_pool3d(s_f, kernel_size=(1, 5, 5), stride=1, padding=(0, 2, 2))
    s_min = -F.max_pool3d(-s_f, kernel_size=(1, 5, 5), stride=1, padding=(0, 2, 2))
    return (s_max != s_min).float() * mk


def oar_mean_hu_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    seg: torch.Tensor,
    mk: torch.Tensor,
    min_vox: int = 40,
    max_organs_per_sample: int = 24,
) -> torch.Tensor:
    """Directly penalize per-organ mean HU error |mean(pred[organ]) - mean(gt[organ])|.
    Matches clinical DVH / water-equivalent stopping power shift.
    """
    diff = pred - gt
    losses = []
    bsz = pred.shape[0]
    for b in range(bsz):
        sb = seg[b, 0]
        mb = mk[b, 0] > 0.5
        db = diff[b, 0]
        uniq = torch.unique(sb[mb])
        uniq = uniq[uniq > 0]
        if uniq.numel() == 0:
            continue
        if uniq.numel() > max_organs_per_sample:
            perm = torch.randperm(uniq.numel(), device=uniq.device)[:max_organs_per_sample]
            uniq = uniq[perm]
        for cid in uniq:
            om = (sb == cid) & mb
            cnt = int(om.sum().item())
            if cnt >= min_vox:
                losses.append(db[om].mean().abs())
    if not losses:
        return pred.new_zeros(())
    return torch.stack(losses).mean()


def oar_boundary_l1_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    seg: torch.Tensor,
    mk: torch.Tensor,
    is_3d: bool = False,
) -> torch.Tensor:
    bnd = _compute_boundary_band_3d(seg, mk) if is_3d else _compute_boundary_band_2d(seg, mk)
    denom = bnd.sum()
    if float(denom.item()) < 16.0:
        return pred.new_zeros(())
    return ((pred - gt).abs() * bnd).sum() / denom.clamp(min=1.0)


class AnatPerceptLossWrapper(nn.Module):
    """Wraps a frozen AnatPerceptNet (2.5D or 3D) to compute multi-scale feature
    perceptual loss + soft organ-logit KL/probability consistency inside body mask.
    """

    def __init__(self, teacher: nn.Module, temp: float = 2.0):
        super().__init__()
        self.teacher = teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.temp = float(temp)

    def forward(
        self,
        pred01: torch.Tensor,
        gt01: torch.Tensor,
        mk: torch.Tensor,
        logit_weight: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (l_feat, l_logit), both fp32 scalars."""
        with torch.amp.autocast("cuda", enabled=False):
            p_in = (pred01.float() * mk.float())
            g_in = (gt01.float() * mk.float())
            p_logits, p_feats = self.teacher(p_in, return_feats=True)
            with torch.no_grad():
                g_logits, g_feats = self.teacher(g_in, return_feats=True)

            # Multi-scale feature L1 + Cosine distance
            f_losses = []
            for pf, gf in zip(p_feats, g_feats):
                # Normalize scale using detached GT feature std for stable weighting
                scale = gf.detach().std().clamp(min=1e-2)
                l_f1 = (pf - gf).abs().mean() / scale
                cos = 1.0 - F.cosine_similarity(pf, gf, dim=1, eps=1e-5).mean()
                f_losses.append(0.7 * l_f1 + 0.3 * cos)
            l_feat = torch.stack(f_losses).mean()

            if logit_weight <= 0.0:
                return l_feat, l_feat.new_zeros(())

            # Organ-probability consistency inside body mask (center slice for 2.5D, full for 3D)
            m_use = mk[:, 1:2].float() if (p_logits.ndim == 4 and mk.shape[1] == 3) else mk[:, 0:1].float()
            t = self.temp
            log_p = F.log_softmax(p_logits / t, dim=1)
            q_g = F.softmax(g_logits / t, dim=1)
            kl_map = -(q_g * (log_p - torch.log(q_g.clamp(min=1e-6)))).sum(dim=1, keepdim=True) * (t * t)
            l_logit = (kl_map * m_use).sum() / m_use.sum().clamp(min=1.0)
            return l_feat, l_logit
