#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_hr_25d_ortho_v9.py — Unified v9 Coronal & Sagittal 2.5D trainer.

Supports:
  - `--plane coronal|sagittal` (reuses exact `predict_native_{coronal,sagittal}_25d` for zero geometry drift)
  - `--arch seresnext` (warm-start from frozen v8 `hr_25d_{coronal,sagittal}.pt` with strictly frozen encoder 2D BN)
  - `--arch sa_convnext` (Scale-Anchored ConvNeXt-Small UNet++)
  - RAM-pooled volume + compact TotalSegmentator organ mask loader with synchronized isotropic Z resampling
  - Exact v8 ortho loss (incl. soft-window L1 & SSIM) + OAR boundary L1 + OAR mean-HU loss
  - Strict blind-test hygiene: `--eval_test 0` by default during exploration
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "exp_v9_rank6") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v9_rank6"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from eval_v9_suite import compute_oar_and_wepl_proxies
from losses_v9 import oar_boundary_l1_loss, oar_mean_hu_loss
from models.perceptual import VGGPerceptual, soft_window_01, ssim_loss
from models.unetpp_enhanced import build_enhanced_model
from organ_vocab import remap_to_compact
from sa_convnext_25d import SAConvNeXtUNetPP
from scripts.eval_native_protocol import (
    init_tissue_accum,
    load_native_case,
    score_native_case,
    summarize_native_results,
)
from scripts.train_arch_exp import _save_latest, _worker_init_fn, masked_l1, ms_loss
from scripts.train_hr_25d import (
    BONE_01_THRESH,
    FastModelEMA,
    HU_MIN,
    HU_RANGE,
    WIN1_RANGE,
    mask_edge_trunc_2d,
)
from scripts.train_hr_25d_coronal import _pad_2d_hw, predict_native_coronal_25d
from scripts.train_hr_25d_sagittal import predict_native_sagittal_25d
from train_hr_25d_v9 import freeze_encoder_bn


def _masked_axis_grad_l1(pred: torch.Tensor, gt: torch.Tensor, mk: torch.Tensor, dim: int) -> torch.Tensor:
    if dim == -2:
        m = mk[..., 1:, :] * mk[..., :-1, :]
        dp = pred[..., 1:, :] - pred[..., :-1, :]
        dg = gt[..., 1:, :] - gt[..., :-1, :]
    else:
        m = mk[..., :, 1:] * mk[..., :, :-1]
        dp = pred[..., :, 1:] - pred[..., :, :-1]
        dg = gt[..., :, 1:] - gt[..., :, :-1]
    return ((dp - dg).abs() * m).sum() / m.sum().clamp(min=1.0)


class NativeOrthoV9PoolDataset(IterableDataset):
    """RAM-pooled Coronal (Y) or Sagittal (X) dataset with paired compact TS organ masks."""

    def __init__(
        self,
        plane: str,
        native_dir: pathlib.Path,
        ts_dir: pathlib.Path,
        subjects: list[str],
        patch_xy: int = 384,
        n_slices: int = 5,
        pool_size: int = 8,
        slices_per_vol: int = 24,
        augment: bool = True,
        seed: int = 43,
    ) -> None:
        super().__init__()
        assert plane in ("coronal", "sagittal")
        self.plane = plane
        self.native_dir = native_dir
        self.ts_dir = ts_dir
        self.patch_xy = int(patch_xy)
        self.n_slices = int(n_slices)
        self.mid = self.n_slices // 2
        self.pool_size = int(pool_size)
        self.slices_per_vol = max(1, int(slices_per_vol))
        self.augment = bool(augment)
        self.seed = int(seed)

        meta_path = native_dir / "meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        self.items: list[tuple[str, pathlib.Path, pathlib.Path | None]] = []
        for s in sorted(subjects):
            anat = s[1:3]
            p = native_dir / "train" / anat / f"{s}.npy"
            sp = ts_dir / anat / f"{s}.npz"
            if p.is_file():
                self.items.append((s, p, sp if sp.is_file() else None))
                if s not in self.meta:
                    mp_sub = native_dir / "meta" / anat / f"{s}.json"
                    if mp_sub.is_file():
                        self.meta[s] = json.loads(mp_sub.read_text(encoding="utf-8"))
        if not self.items:
            raise RuntimeError(f"No native .npy files found in {native_dir}")
        self.pool_size = min(self.pool_size, len(self.items))

    def _load_slot(self, item_idx: int):
        subj, p, sp = self.items[item_idx]
        arr = np.load(p)
        seg = remap_to_compact(np.load(sp)["seg"]).astype(np.uint8) if sp is not None else None
        if self.plane == "coronal":
            active = np.flatnonzero((arr[2] > 0).any(axis=(0, 2)))
        else:
            active = np.flatnonzero((arr[2] > 0).any(axis=(0, 1)))
        return subj, arr, seg, active, 0

    def _build_sample(self, subj: str, arr: np.ndarray, seg: np.ndarray | None, active: np.ndarray, rng: random.Random) -> dict[str, Any]:
        m = self.meta.get(subj, {})
        half = self.mid
        P = self.patch_xy
        sp = m.get("spacing", [1.0, 1.0, 3.0])
        _, D, H, W = arr.shape

        if self.plane == "coronal":
            z_scale = float(sp[2]) / max(float(sp[0]), 1e-4)
            c_idx = int(active[rng.randrange(len(active))]) if active.size > 0 else H // 2
            a0, b0 = max(0, c_idx - half), min(H, c_idx + half + 1)
            rel = [max(0, min(b0 - a0 - 1, y - a0)) for y in range(c_idx - half, c_idx + half + 1)]
            slab = np.asarray(arr[:, :, a0:b0, :], dtype=np.float32)
            w_cb_nat = np.stack([slab[0, :, ri, :] for ri in rel], axis=0)
            w_ct_nat = np.stack([slab[1, :, ri, :] for ri in rel], axis=0)
            w_mk_nat = np.stack([(slab[2, :, ri, :] > 0.5).astype(np.float32) for ri in rel], axis=0)
            seg_mid_nat = seg[:, c_idx, :].astype(np.float32) if seg is not None else np.zeros((D, W), dtype=np.float32)
        else:
            z_scale = float(sp[2]) / max(float(sp[1]), 1e-4)
            c_idx = int(active[rng.randrange(len(active))]) if active.size > 0 else W // 2
            a0, b0 = max(0, c_idx - half), min(W, c_idx + half + 1)
            rel = [max(0, min(b0 - a0 - 1, x - a0)) for x in range(c_idx - half, c_idx + half + 1)]
            slab = np.asarray(arr[:, :, :, a0:b0], dtype=np.float32)
            w_cb_nat = np.stack([slab[0, :, :, ri] for ri in rel], axis=0)
            w_ct_nat = np.stack([slab[1, :, :, ri] for ri in rel], axis=0)
            w_mk_nat = np.stack([(slab[2, :, :, ri] > 0.5).astype(np.float32) for ri in rel], axis=0)
            seg_mid_nat = seg[:, :, c_idx].astype(np.float32) if seg is not None else np.zeros((D, H), dtype=np.float32)

        w_lmk_nat = w_mk_nat.copy()
        az = m.get("active_z") or np.flatnonzero((arr[2] > 0).any(axis=(1, 2))).tolist()
        if len(az) > 4:
            for z in list(az[:2]) + list(az[-2:]):
                zi = int(z)
                if 0 <= zi < D:
                    for k in range(self.n_slices):
                        w_lmk_nat[k, zi, :] = mask_edge_trunc_2d(w_cb_nat[k, zi, :], w_ct_nat[k, zi, :], w_lmk_nat[k, zi, :])

        D_iso = max(D, int(round(D * z_scale)))
        cb_nat01 = torch.clamp((torch.from_numpy(w_cb_nat) - HU_MIN) / HU_RANGE, 0.0, 1.0)
        ct_nat01 = torch.clamp((torch.from_numpy(w_ct_nat) - HU_MIN) / HU_RANGE, 0.0, 1.0)
        mk_nat = torch.from_numpy(w_mk_nat)
        lmk_nat = torch.from_numpy(w_lmk_nat)
        seg_nat = torch.from_numpy(seg_mid_nat).unsqueeze(0)

        cb_nat01, _, _ = _pad_2d_hw(cb_nat01, D, P, 0.0)
        ct_nat01, _, _ = _pad_2d_hw(ct_nat01, D, P, 0.0)
        mk_nat, _, _ = _pad_2d_hw(mk_nat, D, P, 0.0)
        lmk_nat, _, _ = _pad_2d_hw(lmk_nat, D, P, 0.0)
        seg_nat, _, _ = _pad_2d_hw(seg_nat, D, P, 0.0)
        Lp = cb_nat01.shape[-1]

        if Lp == P:
            u0 = 0
        else:
            mk_u = mk_nat[self.mid].any(dim=0).numpy()
            if rng.random() < 0.85 and np.any(mk_u):
                us = np.flatnonzero(mk_u)
                uc = int(us[rng.randrange(len(us))])
                u0 = max(0, min(Lp - P, uc - P // 2 + rng.randint(-P // 4, P // 4)))
            else:
                u0 = rng.randint(0, Lp - P)

        cb_c = (cb_nat01[:, :, u0 : u0 + P] * mk_nat[:, :, u0 : u0 + P]).contiguous()
        ct_c = (ct_nat01[:, :, u0 : u0 + P] * mk_nat[:, :, u0 : u0 + P]).contiguous()
        mk_c = mk_nat[:, :, u0 : u0 + P].contiguous()
        lmk_c = lmk_nat[:, :, u0 : u0 + P].contiguous()
        seg_c = seg_nat[:, :, u0 : u0 + P].contiguous()

        if self.augment and rng.random() < 0.5:
            cb_c = torch.flip(cb_c, dims=(-1,))
            ct_c = torch.flip(ct_c, dims=(-1,))
            mk_c = torch.flip(mk_c, dims=(-1,))
            lmk_c = torch.flip(lmk_c, dims=(-1,))
            seg_c = torch.flip(seg_c, dims=(-1,))

        cb_iso = F.interpolate(cb_c.unsqueeze(0), size=(D_iso, P), mode="bilinear", align_corners=False).squeeze(0)
        ct_iso = F.interpolate(ct_c.unsqueeze(0), size=(D_iso, P), mode="bilinear", align_corners=False).squeeze(0)
        mk_iso = F.interpolate(mk_c.unsqueeze(0), size=(D_iso, P), mode="nearest").squeeze(0)
        lmk_iso = F.interpolate(lmk_c.unsqueeze(0), size=(D_iso, P), mode="nearest").squeeze(0)
        seg_iso = F.interpolate(seg_c.unsqueeze(0), size=(D_iso, P), mode="nearest").squeeze(0)

        if D_iso > P:
            z0 = max(0, (D_iso - P) // 2)
            cb_iso = cb_iso[:, z0 : z0 + P, :]
            ct_iso = ct_iso[:, z0 : z0 + P, :]
            mk_iso = mk_iso[:, z0 : z0 + P, :]
            lmk_iso = lmk_iso[:, z0 : z0 + P, :]
            seg_iso = seg_iso[:, z0 : z0 + P, :]
        else:
            cb_iso, _, _ = _pad_2d_hw(cb_iso, P, P, 0.0)
            ct_iso, _, _ = _pad_2d_hw(ct_iso, P, P, 0.0)
            mk_iso, _, _ = _pad_2d_hw(mk_iso, P, P, 0.0)
            lmk_iso, _, _ = _pad_2d_hw(lmk_iso, P, P, 0.0)
            seg_iso, _, _ = _pad_2d_hw(seg_iso, P, P, 0.0)

        if self.augment and rng.random() < 0.4:
            angle = rng.uniform(-0.1396, 0.1396)
            sx, sy = rng.uniform(0.92, 1.08), rng.uniform(0.92, 1.08)
            tx, ty = rng.uniform(-10.0, 10.0) / (P / 2.0), rng.uniform(-10.0, 10.0) / (P / 2.0)
            ca, sa = math.cos(angle), math.sin(angle)
            theta = torch.tensor([[[ca / sx, -sa / sy, tx], [sa / sx, ca / sy, ty]]], dtype=torch.float32)
            grid = F.affine_grid(theta, (1, 1, P, P), align_corners=False)
            cb_iso = F.grid_sample(cb_iso.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
            ct_iso = F.grid_sample(ct_iso.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
            mk_iso = F.grid_sample(mk_iso.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0)
            lmk_iso = F.grid_sample(lmk_iso.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0)
            seg_iso = F.grid_sample(seg_iso.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0)
            ct_iso = torch.clamp(ct_iso, 0.0, 1.0) * mk_iso

        shift_d = 0.0
        scale_f = 0.0
        if self.augment:
            if rng.random() < 0.6:
                shift_d = rng.uniform(-0.075, 0.075)
                cb_iso = cb_iso + shift_d
            if rng.random() < 0.5:
                scale_f = rng.uniform(-0.12, 0.12)
                cb_iso = cb_iso * (1.0 + scale_f)

        cb_full = torch.clamp(cb_iso, 0.0, 1.0) * mk_iso
        cb_win1 = torch.clamp(cb_full * (HU_RANGE / WIN1_RANGE), 0.0, 1.0) * mk_iso
        x_in = torch.cat([cb_win1, cb_full], dim=0).contiguous()
        m_stack = torch.cat([mk_iso, mk_iso], dim=0).contiguous()

        vs_raw = np.array(m.get("vol_stats_full", [0.0] * 9), dtype=np.float32)
        vs_aug = vs_raw.copy()
        vs_aug[:8] = np.clip((vs_raw[:8] + shift_d) * (1.0 + scale_f), 0.0, 1.0)
        vs_aug[8] = np.float32(vs_raw[8] * abs(1.0 + scale_f))

        s0, s1 = max(0, self.mid - 1), self.mid + 2
        return {
            "x": x_in,
            "m_stack": m_stack,
            "ct3": (ct_iso[s0:s1] * mk_iso[s0:s1]).contiguous(),
            "mk3": lmk_iso[s0:s1].contiguous(),
            "seg_mid": seg_iso.long().contiguous(),
            "vol_stats": torch.from_numpy(vs_aug).contiguous(),
        }

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = random.Random(self.seed + wid * 100003 + (int(time.time() * 1000) % 99991))
        n = len(self.items)
        perm: list[int] = []

        def _next_idx() -> int:
            nonlocal perm
            if not perm:
                perm = list(range(n))
                rng.shuffle(perm)
            return perm.pop()

        pool = [self._load_slot(_next_idx()) for _ in range(self.pool_size)]
        while True:
            slot = rng.randrange(self.pool_size)
            subj, arr, seg, active, used = pool[slot]
            yield self._build_sample(subj, arr, seg, active, rng)
            used += 1
            if used >= self.slices_per_vol:
                pool[slot] = self._load_slot(_next_idx())
            else:
                pool[slot] = (subj, arr, seg, active, used)


@torch.no_grad()
def eval_ortho_split(
    net: nn.Module,
    plane: str,
    native_dir: pathlib.Path,
    subjects: list[str],
    device: torch.device,
    patch_xy: int = 384,
    stride_xy: int = 192,
    tile_batch: int = 8,
    tta: bool = True,
    slice_stride: int = 1,
    compute_msssim: bool = False,
    save_preds_dir: pathlib.Path | None = None,
    ts_masks_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    net.eval()
    if save_preds_dir is not None:
        save_preds_dir.mkdir(parents=True, exist_ok=True)
    meta_p = native_dir / "meta.json"
    meta_all = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    pred_fn = predict_native_coronal_25d if plane == "coronal" else predict_native_sagittal_25d
    t_accum = init_tissue_accum()
    rows = []
    oar_rows = []
    for s in sorted(subjects):
        anat = s[1:3]
        cb_hu, gt_hu, mk_np = load_native_case(native_dir / "train" / anat / f"{s}.npy")
        ms = meta_all.get(s, {})
        vs = np.array(ms["vol_stats_full"], dtype=np.float32) if "vol_stats_full" in ms else None
        sp = ms.get("spacing", [1.0, 1.0, 3.0])
        denom = float(sp[0]) if plane == "coronal" else float(sp[1])
        z_scale = float(sp[2]) / max(denom, 1e-4)
        pr_hu = pred_fn(
            net, cb_hu, mk_np, device, z_scale=z_scale,
            patch_xy=patch_xy, stride_xy=stride_xy, tile_batch=tile_batch,
            tta=tta, vol_stats=vs, slice_stride=slice_stride,
        )
        if save_preds_dir is not None:
            np.save(save_preds_dir / f"{s}.npy", pr_hu.astype(np.float32))
        rows.append(score_native_case(gt_hu, pr_hu, mk_np, s, anat, 0.0, t_accum, compute_msssim=compute_msssim))
        if ts_masks_dir is not None:
            gp = ts_masks_dir / anat / f"{s}.npz"
            if gp.is_file():
                gt_seg = np.load(gp)["seg"].astype(np.uint8)
                oar_rows.append(compute_oar_and_wepl_proxies(pr_hu, gt_hu, mk_np, gt_seg, anat))
    out = summarize_native_results(f"eval_{plane}", rows, t_accum)
    if oar_rows:
        out["oar_proxies"] = {
            k: float(np.nanmean([r[k] for r in oar_rows]))
            for k in ("oar_bnd_mae_hu", "oar_mean_hu_err", "beam_wepl_mm")
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--plane", choices=["coronal", "sagittal"], required=True)
    ap.add_argument("--arch", choices=["seresnext", "sa_convnext"], required=True)
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--freeze_enc_bn", type=int, default=1)
    ap.add_argument("--split_file", default="splits/seed42_2025_ALL.json")
    ap.add_argument("--native_dir", default="data_hr/native_elx_org")
    ap.add_argument("--ts_dir", default="exp_v9_rank6/ts_masks")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_steps", type=int, default=8000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--eval_slice_stride", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=3)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--encoder_lr", type=float, default=1.5e-5)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--oar_bnd_w", type=float, default=0.25)
    ap.add_argument("--oar_mean_w", type=float, default=0.15)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pool_size", type=int, default=8)
    ap.add_argument("--slices_per_vol", type=int, default=24)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--eval_test", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.benchmark = False

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    native_dir, ts_dir = ROOT / a.native_dir, ROOT / a.ts_dir
    out_dir = ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / a.split_file).read_text(encoding="utf-8"))

    if a.arch == "seresnext":
        cfg = {
            "view": a.plane, "backbone": "seresnext50_32x4d", "in_channels": 10, "out_channels": 3, "n_windows": 2,
            "deep_sup": True, "keep_bn": True, "use_scife": True, "use_motion_gate": True,
            "use_dec_res": True, "use_fft_bottleneck": True, "pretrained": (not bool(a.init_ckpt)),
        }
        net = build_enhanced_model(cfg, device=dev)
        if a.init_ckpt:
            ck = torch.load(ROOT / a.init_ckpt, map_location=dev, weights_only=False)
            net.load_state_dict(ck["model_state_dict"], strict=True)
            print(f"[{a.exp_name}] Warm-started from {a.init_ckpt}", flush=True)
    else:
        net = SAConvNeXtUNetPP(in_channels=10, out_channels=3, n_windows=2, pretrained=True, deep_sup=True).to(dev)
        cfg = {"view": a.plane, "arch": "sa_convnext", "backbone": "convnext_small.fb_in22k_ft_in1k_384", "in_channels": 10, "out_channels": 3, "n_windows": 2}

    print(f"[{a.exp_name}] plane={a.plane} arch={a.arch} params={sum(p.numel() for p in net.parameters()):,}", flush=True)
    vgg = VGGPerceptual(win=(-1024.0, 2000.0)).to(dev)
    enc_ids = {id(p) for p in net.encoder.parameters()}
    if a.freeze_enc_bn and a.arch == "seresnext":
        n_fr = freeze_encoder_bn(net)
        print(f"[{a.exp_name}] Strictly FROZE {n_fr} encoder/stem BatchNorm2d layers!", flush=True)

    enc_params = [p for p in net.parameters() if id(p) in enc_ids and p.requires_grad]
    dec_params = [p for p in net.parameters() if id(p) not in enc_ids and p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.encoder_lr}, {"params": dec_params, "lr": a.lr}], weight_decay=1e-4)
    num_steps = 10 if a.smoke else a.num_steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_steps, eta_min=1e-6)
    ema = FastModelEMA(net, a.ema_decay)

    ds = NativeOrthoV9PoolDataset(
        a.plane, native_dir, ts_dir, split["train"], patch_xy=384, n_slices=5,
        pool_size=a.pool_size, slices_per_vol=a.slices_per_vol, augment=True, seed=a.seed,
    )
    dl = DataLoader(
        ds, batch_size=a.batch_size, num_workers=a.num_workers,
        pin_memory=True, persistent_workers=(a.num_workers > 0),
        prefetch_factor=2 if a.num_workers > 0 else None,
        worker_init_fn=_worker_init_fn if a.num_workers > 0 else None,
    )

    step = 0
    best_mae = float("inf")
    history = []
    latest_p = out_dir / "latest.pt"
    if a.resume and latest_p.is_file() and not a.smoke:
        ck = torch.load(latest_p, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model_state_dict"])
        ema.ema.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["opt_state_dict"])
        sched.load_state_dict(ck["sched_state_dict"])
        step = int(ck["step"]); best_mae = float(ck.get("best_mae", best_mae)); history = list(ck.get("history", []))
        print(f"[{a.exp_name}] Resumed step {step} (best_mae={best_mae:.3f})", flush=True)

    it = iter(dl)
    t_log = time.time()
    loss_acc = 0.0
    opt.zero_grad(set_to_none=True)

    while step < num_steps:
        net.train()
        if a.freeze_enc_bn and a.arch == "seresnext":
            freeze_encoder_bn(net)
        sl = 0.0
        for _ in range(a.grad_accum):
            batch = next(it)
            x = batch["x"].to(dev, non_blocking=True)
            ms = batch["m_stack"].to(dev, non_blocking=True)
            ct3 = batch["ct3"].to(dev, non_blocking=True)
            mk3 = batch["mk3"].to(dev, non_blocking=True)
            seg_mid = batch["seg_mid"].to(dev, non_blocking=True)
            vs = batch["vol_stats"].to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                pred, aux = net(x, vol_stats=vs, mask_stack=ms, return_aux=True)
                pc = torch.clamp(pred.float(), 0.0, 1.0)
                gt_f, mk_f = ct3.float(), mk3.float()

                l1 = masked_l1(pc, gt_f, mk_f)
                bm = mk_f * (gt_f >= BONE_01_THRESH).float()
                l_bone = masked_l1(pc, gt_f, bm) if bm.sum() >= 16.0 else l1.new_zeros(())
                l_zg = _masked_axis_grad_l1(pc, gt_f, mk_f, dim=-2)
                l_pg = _masked_axis_grad_l1(pc, gt_f, mk_f, dim=-1)

                pc1, gt1, mk1 = pc[:, 1:2], gt_f[:, 1:2], mk_f[:, 1:2]
                ps1, gs1 = soft_window_01(pc1), soft_window_01(gt1)
                l_soft = masked_l1(ps1, gs1, mk1)
                l_ssim = ssim_loss(pc1 * mk1, gt1 * mk1, mk1)
                l_soft_ssim = ssim_loss(ps1 * mk1, gs1 * mk1, mk1)
                l_ms = ms_loss(pc1, gt1, mk1)
                l_vgg = vgg(pc1 * mk1, gt1 * mk1)
                l_ds = sum(masked_l1(torch.clamp(aj.float(), 0.0, 1.0), gt_f, mk_f) for aj in aux) / max(1, len(aux)) if aux else l1.new_zeros(())

                l_oar_b = oar_boundary_l1_loss(pc1, gt1, seg_mid, mk1, is_3d=False) if a.oar_bnd_w > 0 else l1.new_zeros(())
                l_oar_m = oar_mean_hu_loss(pc1, gt1, seg_mid, mk1) if a.oar_mean_w > 0 else l1.new_zeros(())

                loss = (
                    l1 + 0.50 * l_bone + 0.15 * l_zg + 0.10 * l_pg
                    + 0.10 * l_ssim + 0.08 * l_soft_ssim + 0.10 * l_ms
                    + 0.02 * l_vgg + 0.50 * l_soft + 0.20 * l_ds
                    + a.oar_bnd_w * l_oar_b + a.oar_mean_w * l_oar_m
                ) / float(a.grad_accum)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step+1}")
            loss.backward()
            sl += float(loss.item())

        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step(); ema.update(net)
        step += 1; loss_acc += sl

        if step % 200 == 0 or (a.smoke and step in (1, 5, 10)):
            denom = 1 if a.smoke else 200
            print(f"  [{a.exp_name} {step}/{num_steps}] loss={loss_acc/denom:.4f} lr={opt.param_groups[1]['lr']:.2e} ({time.time()-t_log:.1f}s)", flush=True)
            loss_acc = 0.0; t_log = time.time()

        if (step % a.eval_every == 0 or step == num_steps) and not a.smoke:
            ev = eval_ortho_split(
                ema.ema, a.plane, native_dir, split["val"], dev,
                slice_stride=a.eval_slice_stride, compute_msssim=False, ts_masks_dir=ts_dir,
            )
            v_mae = float(ev["overall"]["mae_hu"]["mean"])
            v_bone = float(ev["by_tissue"]["bone"]["mae"])
            v_soft = float(ev["by_tissue"]["soft"]["mae"])
            op = ev.get("oar_proxies", {})
            v_ob = float(op.get("oar_bnd_mae_hu", float("nan")))
            v_om = float(op.get("oar_mean_hu_err", float("nan")))
            tag = ""
            if v_mae < best_mae:
                best_mae = v_mae
                _save_latest(out_dir / "best_mae.pt", {"step": step, "model_state_dict": ema.ema.state_dict(), "args": cfg, "val_mae": v_mae})
                tag = " *BEST*"
            history.append({"step": step, "val_mae": v_mae, "val_bone": v_bone, "val_soft": v_soft, "oar_bnd": v_ob, "oar_mean": v_om})
            _save_latest(latest_p, {"step": step, "model_state_dict": net.state_dict(), "ema_state_dict": ema.ema.state_dict(),
                                    "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(),
                                    "best_mae": best_mae, "history": history, "args": cfg})
            print(f"  [EVAL {step}] val MAE={v_mae:.3f} Bone={v_bone:.2f} Soft={v_soft:.2f} OAR_bnd={v_ob:.2f} OAR_mean={v_om:.2f} (best={best_mae:.3f}){tag}", flush=True)

    if a.smoke:
        net.eval()
        with torch.no_grad():
            p1 = torch.clamp(net(x[:1], vol_stats=vs[:1], mask_stack=ms[:1]).float(), 0.0, 1.0)
            p2 = torch.clamp(net(torch.clamp(x[:1] * 1.5, 0.0, 1.0) * ms[:1], vol_stats=vs[:1], mask_stack=ms[:1]).float(), 0.0, 1.0)
            diff_hu = float(((p2[:, 1:2] - p1[:, 1:2]).abs() * ms[:1, 1:2]).sum() / ms[:1, 1:2].sum().clamp(min=1.0) * HU_RANGE)
        print(f"[SMOKE_ORTHO_V9_OK] plane={a.plane} arch={a.arch} scale_1.5x_resp={diff_hu:.2f} HU", flush=True)
        return

    ck_b = torch.load(out_dir / "best_mae.pt", map_location=dev, weights_only=False)
    ema.ema.load_state_dict(ck_b["model_state_dict"])
    v_ev = eval_ortho_split(ema.ema, a.plane, native_dir, split["val"], dev, slice_stride=1, compute_msssim=True, save_preds_dir=out_dir / "val_preds", ts_masks_dir=ts_dir)
    (out_dir / "val_eval.json").write_text(json.dumps(v_ev, indent=2), encoding="utf-8")
    msg = f"[{a.exp_name} DONE] VAL MAE={v_ev['overall']['mae_hu']['mean']:.3f}"
    if a.eval_test:
        t_ev = eval_ortho_split(ema.ema, a.plane, native_dir, split["test"], dev, slice_stride=1, compute_msssim=True, save_preds_dir=out_dir / "test_preds", ts_masks_dir=ts_dir)
        (out_dir / "test_eval.json").write_text(json.dumps(t_ev, indent=2), encoding="utf-8")
        msg += f" | TEST MAE={t_ev['overall']['mae_hu']['mean']:.3f}"
    print(msg, flush=True)


if __name__ == "__main__":
    main()
