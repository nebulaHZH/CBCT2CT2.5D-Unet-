#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_fullz_axial.py — Fast single-axial FullZ-SA-ConvNeXt-2.5D slab trainer.

Features:
  - Contiguous D_slab (default 4) full-FOV 512x512 slabs with slab-consistent geometry aug
  - Physics-grounded 3D low-frequency scatter/cupping bias field aug calibrated to measured
    dataset p05/p95 = [-175, +164] HU!
  - Controlled ablation flags:
      --use_fullz 0/1        (CrossSliceZMixBlock 1D-Z + Global Z-Attn)
      --use_cond 0/1         (RegionSpacingFiLM)
      --use_map_shift 0/1    (Misalignment-Aware MAP-Shift L1)
      --use_hard_oar 0/1     (Multi-scale inverse-sqrt organ-area boundary loss)
      --use_zgrad3d 0/1      (Direct 3D Z finite-difference loss across slab)
      --use_scatter_aug 0/1  (3D cupping/shading scatter bias field)
  - Supports both 618-train/78-val ablations AND 5-fold 774-case CV (--fold_idx 0..4)!
  - Strict read-only reuse of exp_v9_rank6/ts_masks and teacher_25d/best.pt.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import math
import pathlib
import random
import sys
import time
from typing import Any, List, Tuple

faulthandler.enable()

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "exp_v9_rank6") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v9_rank6"))
if str(ROOT / "exp_v10_top3_axial") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v10_top3_axial"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from anat_teacher import AnatPerceptNet25D
from eval_v9_suite import compute_oar_and_wepl_proxies
from fullz_saconvnext import (
    FullZ_SAConvNeXtUNetPP,
    HU_MIN,
    HU_RANGE,
    WIN1_RANGE,
    _pad_to_min_hw,
    make_cond_vec,
    predict_fullz_volume,
)
from losses_v9 import AnatPerceptLossWrapper, oar_boundary_l1_loss, oar_mean_hu_loss
from losses_v10 import hard_oar_boundary_loss, map_shift_l1_loss, slab_zgrad_loss
from models.perceptual import VGGPerceptual, ssim_loss
from organ_vocab import NUM_CLASSES, remap_to_compact
from scripts.eval_native_protocol import init_tissue_accum, load_native_case, score_native_case, summarize_native_results
from scripts.train_arch_exp import _save_latest, _worker_init_fn, masked_l1, ms_loss
from scripts.train_hr_25d import BONE_01_THRESH, FastModelEMA, mask_edge_trunc_2d


def make_5fold_all774(split_path: pathlib.Path, seed: int = 42) -> List[List[str]]:
    """Deterministic stratified 5-fold split across ALL 774 cases (anatomy x center)."""
    sp = json.loads(split_path.read_text(encoding="utf-8"))
    all_subjs = sorted(set(sp["train"]) | set(sp["val"]) | set(sp["test"]))
    rng = random.Random(seed)
    strata: dict[str, list[str]] = {}
    for s in all_subjs:
        key = s[1:4]  # e.g. ABA, HNB, THC
        strata.setdefault(key, []).append(s)
    folds: List[List[str]] = [[] for _ in range(5)]
    for key in sorted(strata.keys()):
        items = sorted(strata[key])
        rng.shuffle(items)
        for i, s in enumerate(items):
            folds[i % 5].append(s)
    return [sorted(f) for f in folds]


def apply_3d_scatter_bias_aug(cb_full: torch.Tensor, mk: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
    """Physics-grounded smooth 3D low-frequency scatter/cupping bias field.
    cb_full, mk: (S, H, W) float in [0, 1].
    Calibrated to real dataset p05/p95 = [-175, +164] HU (additive +-0.045 * 4095 = +-184 HU).
    """
    S, H, W = cb_full.shape
    # Multiplicative cupping/shading (+-8%)
    ys = torch.linspace(-1.0, 1.0, H, dtype=torch.float32).view(1, H, 1)
    xs = torch.linspace(-1.0, 1.0, W, dtype=torch.float32).view(1, 1, W)
    zs = torch.linspace(-1.0, 1.0, S, dtype=torch.float32).view(S, 1, 1)
    r2 = xs * xs + ys * ys

    g_mul = random.uniform(0.90, 1.10)
    a_x = random.uniform(-0.045, 0.045)
    a_y = random.uniform(-0.045, 0.045)
    a_z = random.uniform(-0.025, 0.025)
    a_cup = random.uniform(-0.075, 0.075)
    field_mul = g_mul + a_x * xs + a_y * ys + a_z * zs + a_cup * r2

    # Additive scatter haze (+-0.045 ~ +-184 HU)
    g_add = random.uniform(-0.045, 0.045)
    b_x = random.uniform(-0.020, 0.020)
    b_y = random.uniform(-0.020, 0.020)
    b_cup = random.uniform(-0.030, 0.030)
    field_add = g_add + b_x * xs + b_y * ys + b_cup * r2

    out = cb_full * field_mul + field_add
    if random.random() < 0.35:
        sigma = random.uniform(0.002, 0.008)
        out = out + torch.randn_like(out) * sigma
    return torch.clamp(out, 0.0, 1.0) * mk, g_add, g_mul


class NativeFullZSlabDataset(Dataset):
    """Samples contiguous `slab_d` active axial slices per patient with context +-2 slices."""

    def __init__(
        self,
        native_dir: pathlib.Path,
        ts_dir: pathlib.Path,
        subjects: List[str],
        slab_d: int = 4,
        patch_xy: int = 512,
        augment: bool = True,
        use_scatter_aug: bool = True,
    ):
        self.native_dir = native_dir
        self.ts_dir = ts_dir
        self.slab_d = int(slab_d)
        self.patch_xy = int(patch_xy)
        self.augment = bool(augment)
        self.use_scatter_aug = bool(use_scatter_aug)
        self.meta = {}
        self.items = []
        for s in sorted(subjects):
            anat = s[1:3]
            p = native_dir / "train" / anat / f"{s}.npy"
            sp = ts_dir / anat / f"{s}.npz"
            if p.is_file():
                self.items.append((s, p, sp if sp.is_file() else None))
                mp = native_dir / "meta" / anat / f"{s}.json"
                if mp.is_file():
                    self.meta[s] = json.loads(mp.read_text(encoding="utf-8"))
        if not self.items:
            raise RuntimeError("No native volumes found!")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        subj, p, seg_p = self.items[idx]
        m = self.meta.get(subj, {})
        anat = subj[1:3]
        spacing = tuple(float(v) for v in m.get("spacing", [1.0, 1.0, 3.0]))
        P = self.patch_xy
        sd = self.slab_d
        half = 2

        arr = np.load(p, mmap_mode="r")
        try:
            _, D, H, W = arr.shape
            az = m.get("active_z") or list(range(D))
            z_min, z_max = int(az[0]), int(az[-1])
            span = z_max - z_min + 1
            if span <= sd:
                zc0 = z_min
            else:
                zc0 = random.randint(z_min, z_max - sd + 1)
            # Load raw window [zc0 - 2, zc0 + sd + 1] (sd + 4 slices total)
            raw_idxs = [max(0, min(D - 1, zc0 - half + t)) for t in range(sd + 2 * half)]
            w_cb = np.stack([np.array(arr[0, zi], dtype=np.float32) for zi in raw_idxs], axis=0)
            w_ct = np.stack([np.array(arr[1, zi], dtype=np.float32) for zi in raw_idxs], axis=0)
            w_mk = np.stack([(np.array(arr[2, zi], dtype=np.float32) > 0.5).astype(np.float32) for zi in raw_idxs], axis=0)
            w_lmk = w_mk.copy()
            if len(az) > 4:
                edge_set = set(int(z) for z in az[:2]) | set(int(z) for z in az[-2:])
                for t, zi in enumerate(raw_idxs):
                    if int(zi) in edge_set:
                        w_lmk[t] = mask_edge_trunc_2d(w_cb[t], w_ct[t], w_lmk[t])
        finally:
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()
            del arr

        # Load paired TS organ segmentation for the sd center slices
        c_idxs = [max(0, min(D - 1, zc0 + t)) for t in range(sd)]
        if seg_p is not None:
            seg_vol = np.load(seg_p)["seg"]
            w_seg = np.stack([remap_to_compact(seg_vol[zi]) for zi in c_idxs], axis=0)
        else:
            w_seg = np.zeros((sd, H, W), dtype=np.uint8)

        w_cb, _, _ = _pad_to_min_hw(w_cb, P, P, HU_MIN)
        w_ct, _, _ = _pad_to_min_hw(w_ct, P, P, HU_MIN)
        w_mk, _, _ = _pad_to_min_hw(w_mk, P, P, 0.0)
        w_lmk, _, _ = _pad_to_min_hw(w_lmk, P, P, 0.0)
        w_seg_f, _, _ = _pad_to_min_hw(w_seg.astype(np.float32), P, P, 0.0)
        w_seg = w_seg_f.astype(np.uint8)
        _, Hp, Wp = w_cb.shape

        if Hp == P and Wp == P:
            y0 = x0 = 0
        else:
            # Center on body bbox when cropping H/W > 512 (rare: 1/774 cases)
            y0 = random.randint(0, Hp - P)
            x0 = random.randint(0, Wp - P)

        cb_crop = torch.from_numpy(w_cb[:, y0:y0+P, x0:x0+P].copy())
        ct_crop = torch.from_numpy(w_ct[:, y0:y0+P, x0:x0+P].copy())
        mk_crop = torch.from_numpy(w_mk[:, y0:y0+P, x0:x0+P].copy())
        lmk_crop = torch.from_numpy(w_lmk[:, y0:y0+P, x0:x0+P].copy())
        seg_crop = torch.from_numpy(w_seg[:, y0:y0+P, x0:x0+P].astype(np.int64))

        cb_full = torch.clamp((cb_crop - HU_MIN) / HU_RANGE, 0.0, 1.0) * mk_crop
        ct01 = torch.clamp((ct_crop - HU_MIN) / HU_RANGE, 0.0, 1.0) * mk_crop

        shift_d, scale_f = 0.0, 1.0
        if self.augment:
            if random.random() < 0.5:
                cb_full = cb_full.flip(-1); ct01 = ct01.flip(-1); mk_crop = mk_crop.flip(-1); lmk_crop = lmk_crop.flip(-1); seg_crop = seg_crop.flip(-1)
            if random.random() < 0.30:
                k_rot = random.randrange(1, 4)
                cb_full = torch.rot90(cb_full, k_rot, (-2, -1))
                ct01 = torch.rot90(ct01, k_rot, (-2, -1))
                mk_crop = torch.rot90(mk_crop, k_rot, (-2, -1))
                lmk_crop = torch.rot90(lmk_crop, k_rot, (-2, -1))
                seg_crop = torch.rot90(seg_crop, k_rot, (-2, -1))
            if random.random() < 0.5:
                angle = random.uniform(-0.15, 0.15)
                sx, sy = random.uniform(0.92, 1.08), random.uniform(0.92, 1.08)
                tx, ty = random.uniform(-12.0, 12.0) / (P / 2.0), random.uniform(-12.0, 12.0) / (P / 2.0)
                ca, sa = math.cos(angle), math.sin(angle)
                theta = torch.tensor([[ca / sx, -sa / sy, tx], [sa / sx, ca / sy, ty]], dtype=torch.float32).unsqueeze(0)
                grid = F.affine_grid(theta, (1, 1, P, P), align_corners=False)
                cb_full = F.grid_sample(cb_full.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
                ct01 = F.grid_sample(ct01.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
                mk_crop = (F.grid_sample(mk_crop.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0) > 0.5).float()
                lmk_crop = (F.grid_sample(lmk_crop.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0) > 0.5).float()
                seg_crop = F.grid_sample(seg_crop.float().unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0).long()
                cb_full = cb_full * mk_crop
                ct01 = ct01 * mk_crop
            # Slight Z-flip (anatomically safe for cupping/Z-context generalization)
            if random.random() < 0.25:
                cb_full = cb_full.flip(0); ct01 = ct01.flip(0); mk_crop = mk_crop.flip(0); lmk_crop = lmk_crop.flip(0); seg_crop = seg_crop.flip(0)
            if self.use_scatter_aug and random.random() < 0.70:
                cb_full, shift_d, scale_f = apply_3d_scatter_bias_aug(cb_full, mk_crop)
            else:
                if random.random() < 0.6:
                    shift_d = random.uniform(-0.06, 0.06)
                    cb_full = cb_full + shift_d
                if random.random() < 0.5:
                    scale_f = random.uniform(0.90, 1.10)
                    cb_full = cb_full * scale_f
                cb_full = torch.clamp(cb_full, 0.0, 1.0) * mk_crop

        cb_w1 = torch.clamp(cb_full * (HU_RANGE / WIN1_RANGE), 0.0, 1.0) * mk_crop
        # Slice into sd overlapping 5-slice inputs + 3-slice CT targets
        xs_l, ms_l, ct3_l, mk3_l, cbw2_mid_l = [], [], [], [], []
        for t in range(sd):
            xs_l.append(torch.cat([cb_w1[t:t+5], cb_full[t:t+5]], dim=0))
            ms_l.append(torch.cat([mk_crop[t:t+5], mk_crop[t:t+5]], dim=0))
            ct3_l.append(ct01[t+1:t+4])
            mk3_l.append(lmk_crop[t+1:t+4])
            cbw2_mid_l.append(cb_full[t+2:t+3])

        stats9 = m.get("vol_stats_full")
        if stats9 and len(stats9) == 9:
            vs_arr = np.array(stats9, dtype=np.float32)
            vs_arr[:8] = np.clip((vs_arr[:8] * scale_f) + shift_d, 0.0, 1.0)
            vs_arr[8] = np.float32(vs_arr[8] * abs(scale_f))
            vs = torch.from_numpy(vs_arr)
        else:
            vs = torch.zeros((9,), dtype=torch.float32)

        cond = torch.from_numpy(make_cond_vec(spacing, anat))
        return {
            "x": torch.stack(xs_l, dim=0),             # (sd, 10, P, P)
            "m_stack": torch.stack(ms_l, dim=0),       # (sd, 10, P, P)
            "ct3": torch.stack(ct3_l, dim=0),          # (sd, 3, P, P)
            "mk3": torch.stack(mk3_l, dim=0),          # (sd, 3, P, P)
            "cb_mid": torch.stack(cbw2_mid_l, dim=0),  # (sd, 1, P, P)
            "seg_mid": seg_crop.unsqueeze(1),          # (sd, 1, P, P)
            "vol_stats": vs.unsqueeze(0).expand(sd, -1).contiguous(),
            "cond": cond.unsqueeze(0).expand(sd, -1).contiguous(),
        }


@torch.no_grad()
def eval_fullz_split(
    net: FullZ_SAConvNeXtUNetPP,
    native_dir: pathlib.Path,
    subjects: List[str],
    device: torch.device,
    patch_xy: int = 512,
    compute_msssim: bool = False,
    save_preds_dir: pathlib.Path | None = None,
    ts_masks_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    net.eval()
    if save_preds_dir:
        save_preds_dir.mkdir(parents=True, exist_ok=True)
    t_accum = init_tissue_accum()
    rows, oar_rows = [], []
    for s in sorted(subjects):
        anat = s[1:3]
        cb_hu, gt_hu, mk_np = load_native_case(native_dir / "train" / anat / f"{s}.npy")
        mp = native_dir / "meta" / anat / f"{s}.json"
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        sp = tuple(float(v) for v in meta.get("spacing", [1.0, 1.0, 3.0]))
        t0 = time.perf_counter()
        pr_hu = predict_fullz_volume(
            net, cb_hu, mk_np, device, patch_xy=patch_xy, stride_xy=256,
            spacing=sp, anatomy=anat, amp_dtype=torch.float16, chunk=4, use_tta=True,
        )
        dt = time.perf_counter() - t0
        if save_preds_dir:
            np.save(save_preds_dir / f"{s}.npy", pr_hu.astype(np.float32))
        rows.append(score_native_case(gt_hu, pr_hu, mk_np, s, anat, dt, t_accum, compute_msssim=compute_msssim))
        if ts_masks_dir is not None:
            gp = ts_masks_dir / anat / f"{s}.npz"
            if gp.is_file():
                oar_rows.append(compute_oar_and_wepl_proxies(pr_hu, gt_hu, mk_np, np.load(gp)["seg"].astype(np.uint8), anat))
    out = summarize_native_results("eval_fullz", rows, t_accum)
    if oar_rows:
        out["oar_proxies"] = {
            k: float(np.nanmean([r[k] for r in oar_rows]))
            for k in ("oar_bnd_mae_hu", "oar_mean_hu_err", "beam_wepl_mm")
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--backbone", default="convnext_small.fb_in22k_ft_in1k_384")
    ap.add_argument("--init_ckpt", default="exp_v9_rank6/checkpoints/exp92_saconvnext_axial/best_mae.pt")
    ap.add_argument("--teacher25d_ckpt", default="exp_v9_rank6/checkpoints/teacher_25d/best.pt")
    ap.add_argument("--split_file", default="splits/seed42_2025_ALL.json")
    ap.add_argument("--fold_idx", type=int, default=-1, help="-1 uses split train/val; 0..4 uses 5-fold all-774")
    ap.add_argument("--native_dir", default="data_hr/native_elx_org")
    ap.add_argument("--ts_dir", default="exp_v9_rank6/ts_masks")
    ap.add_argument("--patch_xy", type=int, default=512)
    ap.add_argument("--slab_d", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--num_steps", type=int, default=6000)
    ap.add_argument("--eval_every", type=int, default=1500)
    ap.add_argument("--warmup_steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--encoder_lr", type=float, default=1.5e-5)
    ap.add_argument("--ema_decay", type=float, default=0.996)
    ap.add_argument("--use_fullz", type=int, default=1)
    ap.add_argument("--use_cond", type=int, default=1)
    ap.add_argument("--use_map_shift", type=int, default=0)
    ap.add_argument("--use_hard_oar", type=int, default=0)
    ap.add_argument("--use_zgrad3d", type=int, default=1)
    ap.add_argument("--use_scatter_aug", type=int, default=1)
    ap.add_argument("--mse_w", type=float, default=1.5)
    ap.add_argument("--anat_feat_w", type=float, default=0.015)
    ap.add_argument("--anat_logit_w", type=float, default=0.0035)
    ap.add_argument("--oar_bnd_w", type=float, default=0.18)
    ap.add_argument("--oar_mean_w", type=float, default=0.20)
    ap.add_argument("--num_workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--disable_cudnn", type=int, default=(1 if sys.platform == "win32" else 0))
    ap.add_argument("--eval_test", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.benchmark = False
        if a.disable_cudnn:
            torch.backends.cudnn.enabled = False
            print(f"[{a.exp_name}] Disabled cuDNN (Windows torch 2.14 ConvNeXt backward safety)", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    native_dir, ts_dir = ROOT / a.native_dir, ROOT / a.ts_dir
    out_dir = ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    split_path = ROOT / a.split_file
    sp = json.loads(split_path.read_text(encoding="utf-8"))
    if a.fold_idx >= 0:
        folds = make_5fold_all774(split_path, seed=42)
        val_subjs = folds[a.fold_idx]
        train_subjs = sorted([s for k, f in enumerate(folds) if k != a.fold_idx for s in f])
        test_subjs = []
    else:
        train_subjs, val_subjs, test_subjs = sp["train"], sp["val"], sp["test"]

    print(f"[{a.exp_name}] train={len(train_subjs)} val={len(val_subjs)} fold={a.fold_idx} fullz={a.use_fullz} cond={a.use_cond} map={a.use_map_shift} hoar={a.use_hard_oar} z3d={a.use_zgrad3d} scat={a.use_scatter_aug}", flush=True)

    cfg = {
        "arch": "fullz_sa_convnext",
        "backbone": a.backbone,
        "in_channels": 10,
        "out_channels": 3,
        "n_windows": 2,
        "use_fullz": bool(a.use_fullz),
        "use_cond": bool(a.use_cond),
        "patch_xy": a.patch_xy,
    }
    use_pretrained = not (a.init_ckpt and (ROOT / a.init_ckpt).is_file())
    net = FullZ_SAConvNeXtUNetPP(
        in_channels=10, out_channels=3, backbone=a.backbone, n_windows=2,
        pretrained=use_pretrained, deep_sup=True,
        use_fullz=bool(a.use_fullz), use_cond=bool(a.use_cond), grad_checkpoint=True,
    ).to(dev)
    if a.init_ckpt and (ROOT / a.init_ckpt).is_file():
        ck_i = torch.load(ROOT / a.init_ckpt, map_location="cpu", weights_only=False)
        sd = ck_i.get("model_state_dict", ck_i)
        miss, unexp = net.load_state_dict(sd, strict=False)
        print(f"[{a.exp_name}] Warm-started from {a.init_ckpt} (missing={len(miss)}, unexp={len(unexp)})", flush=True)

    teacher_loss = None
    if a.teacher25d_ckpt and (ROOT / a.teacher25d_ckpt).is_file():
        tck = torch.load(ROOT / a.teacher25d_ckpt, map_location=dev, weights_only=False)
        tnet = AnatPerceptNet25D(num_classes=int(tck.get("num_classes", NUM_CLASSES)), in_slices=3, pretrained=False).to(dev)
        tnet.load_state_dict(tck["model_state_dict"])
        teacher_loss = AnatPerceptLossWrapper(tnet, temp=2.0).to(dev)
        print(f"[{a.exp_name}] Loaded frozen AnatPerceptNet25D (val_dice={tck.get('val_dice', 0):.4f})", flush=True)
    vgg = VGGPerceptual(win=(-1024.0, 2000.0)).to(dev)

    enc_ids = {id(p) for p in net.encoder.parameters()}
    enc_params = [p for p in net.parameters() if id(p) in enc_ids and p.requires_grad]
    dec_params = [p for p in net.parameters() if id(p) not in enc_ids and p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.encoder_lr}, {"params": dec_params, "lr": a.lr}], weight_decay=1e-4)

    num_steps = 4 if a.smoke else a.num_steps
    def _lr_mult(s: int) -> float:
        if s < a.warmup_steps and not a.smoke:
            return float(s + 1) / float(max(1, a.warmup_steps))
        prog = float(s - min(s, a.warmup_steps)) / float(max(1, num_steps - a.warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    ema = FastModelEMA(net, a.ema_decay)

    ds = NativeFullZSlabDataset(
        native_dir, ts_dir, train_subjs, slab_d=a.slab_d, patch_xy=a.patch_xy,
        augment=True, use_scatter_aug=bool(a.use_scatter_aug),
    )
    dl = DataLoader(
        ds, batch_size=1, shuffle=True, num_workers=a.num_workers,
        pin_memory=True, persistent_workers=(a.num_workers > 0),
        prefetch_factor=2 if a.num_workers > 0 else None,
        worker_init_fn=_worker_init_fn if a.num_workers > 0 else None,
    )

    step, best_mae, history = 0, float("inf"), []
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
        sl = 0.0
        for _ in range(a.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl); batch = next(it)
            # squeeze batch=1 -> (slab_d, ...)
            x = batch["x"].squeeze(0).to(dev, non_blocking=True)
            ms = batch["m_stack"].squeeze(0).to(dev, non_blocking=True)
            ct3 = batch["ct3"].squeeze(0).to(dev, non_blocking=True)
            mk3 = batch["mk3"].squeeze(0).to(dev, non_blocking=True)
            cb_mid = batch["cb_mid"].squeeze(0).to(dev, non_blocking=True)
            seg_mid = batch["seg_mid"].squeeze(0).to(dev, non_blocking=True)
            vs = batch["vol_stats"].squeeze(0).to(dev, non_blocking=True)
            cond = batch["cond"].squeeze(0).to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                pred, aux = net(x, vol_stats=vs, mask_stack=ms, cond=cond, slab_d=a.slab_d, return_aux=True)
                pc = torch.clamp(pred.float(), 0.0, 1.0)
                gt_f, mk_f = ct3.float(), mk3.float()
                pc1, gt1, mk1 = pc[:, 1:2], gt_f[:, 1:2], mk_f[:, 1:2]

                if a.use_map_shift:
                    l_pix = map_shift_l1_loss(pc1, gt1, cb_mid, mk1) * 0.70 + masked_l1(pc, gt_f, mk_f) * 0.30
                else:
                    l_pix = masked_l1(pc, gt_f, mk_f)

                bm = mk_f * (gt_f >= BONE_01_THRESH).float()
                l_bone = masked_l1(pc, gt_f, bm) if bm.sum() >= 16.0 else l_pix.new_zeros(())
                l_mse = (((pc1 - gt1) ** 2) * mk1).sum() / mk1.sum().clamp(min=1.0) if a.mse_w > 0 else l_pix.new_zeros(())

                # Intra-triplet Z-grad + true 3D slab Z-grad across all sd slices
                m01 = mk_f[:, 0:1] * mk_f[:, 1:2]
                m12 = mk_f[:, 1:2] * mk_f[:, 2:3]
                l_zg = 0.5 * (
                    (((pc[:, 1:2] - pc[:, 0:1]) - (gt_f[:, 1:2] - gt_f[:, 0:1])).abs() * m01).sum() / m01.sum().clamp(min=1.0)
                    + (((pc[:, 2:3] - pc[:, 1:2]) - (gt_f[:, 2:3] - gt_f[:, 1:2])).abs() * m12).sum() / m12.sum().clamp(min=1.0)
                )
                l_z3d = slab_zgrad_loss(pc1, gt1, mk1, slab_d=a.slab_d) if a.use_zgrad3d else l_pix.new_zeros(())

                # Heavy perceptual losses on 2 random slices per slab for fast step time!
                pick2 = torch.randperm(a.slab_d, device=dev)[:min(2, a.slab_d)]
                p1_s, g1_s, m1_s = pc1[pick2], gt1[pick2], mk1[pick2]
                l_ssim = ssim_loss(p1_s * m1_s, g1_s * m1_s, m1_s)
                l_ms = ms_loss(p1_s, g1_s, m1_s)
                l_vgg = vgg(p1_s * m1_s, g1_s * m1_s)
                l_ds = sum(masked_l1(torch.clamp(aj.float(), 0.0, 1.0), gt_f, mk_f) for aj in aux) / max(1, len(aux)) if aux else l_pix.new_zeros(())

                if a.use_hard_oar:
                    l_oar_b = hard_oar_boundary_loss(pc1, gt1, seg_mid, mk1) if a.oar_bnd_w > 0 else l_pix.new_zeros(())
                else:
                    l_oar_b = oar_boundary_l1_loss(pc1, gt1, seg_mid, mk1, is_3d=False) if a.oar_bnd_w > 0 else l_pix.new_zeros(())
                l_oar_m = oar_mean_hu_loss(p1_s, g1_s, seg_mid[pick2], m1_s) if a.oar_mean_w > 0 else l_pix.new_zeros(())

                if teacher_loss is not None and (a.anat_feat_w > 0 or a.anat_logit_w > 0):
                    l_af, l_al = teacher_loss(pc[pick2], gt_f[pick2], mk_f[pick2], logit_weight=a.anat_logit_w)
                else:
                    l_af = l_al = l_pix.new_zeros(())

                loss = (
                    l_pix + 0.50 * l_bone + a.mse_w * l_mse
                    + 0.12 * l_zg + (0.18 * l_z3d if a.use_zgrad3d else 0.0)
                    + 0.10 * l_ssim + 0.10 * l_ms + 0.02 * l_vgg + 0.20 * l_ds
                    + a.oar_bnd_w * l_oar_b + a.oar_mean_w * l_oar_m
                    + a.anat_feat_w * l_af + a.anat_logit_w * l_al
                ) / float(a.grad_accum)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step+1}")
            loss.backward()
            sl += float(loss.item())

        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step(); ema.update(net)
        step += 1; loss_acc += sl

        if step % 100 == 0 or a.smoke:
            denom = 1 if a.smoke else 100
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"  [{a.exp_name} {step}/{num_steps}] loss={loss_acc/denom:.4f} lr={opt.param_groups[1]['lr']:.2e} vram={vram_gb:.2f}GB ({time.time()-t_log:.1f}s)", flush=True)
            loss_acc = 0.0; t_log = time.time()

        if step % 1000 == 0 and step % a.eval_every != 0 and step != num_steps and not a.smoke:
            _save_latest(latest_p, {
                "step": step, "model_state_dict": net.state_dict(), "ema_state_dict": ema.ema.state_dict(),
                "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(),
                "best_mae": best_mae, "history": history, "args": cfg,
            })
            print(f"  [CKPT {step}] saved latest.pt", flush=True)

        if (step % a.eval_every == 0 or step == num_steps) and not a.smoke:
            ev = eval_fullz_split(ema.ema, native_dir, val_subjs, dev, patch_xy=a.patch_xy, compute_msssim=False, ts_masks_dir=ts_dir)
            v_mae = float(ev["overall"]["mae_hu"]["mean"])
            v_psnr = float(ev["overall"]["psnr_body"]["mean"])
            v_zg = float(ev["overall"]["z_grad_mae_hu"]["mean"])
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
            history.append({"step": step, "val_mae": v_mae, "val_psnr": v_psnr, "val_zg": v_zg, "bone": v_bone, "soft": v_soft, "oar_bnd": v_ob, "oar_mean": v_om})
            _save_latest(latest_p, {
                "step": step, "model_state_dict": net.state_dict(), "ema_state_dict": ema.ema.state_dict(),
                "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(),
                "best_mae": best_mae, "history": history, "args": cfg,
            })
            print(f"  [EVAL {step}] val MAE={v_mae:.3f} PSNR={v_psnr:.3f} Zg={v_zg:.2f} Bone={v_bone:.2f} Soft={v_soft:.2f} OAR_b={v_ob:.2f} OAR_m={v_om:.2f} (best={best_mae:.3f}){tag}", flush=True)

    if a.smoke:
        print(f"[SMOKE_TRAIN_OK] peak_vram={torch.cuda.max_memory_allocated()/(1024**3):.2f}GB", flush=True)
        return

    ck_b = torch.load(out_dir / "best_mae.pt", map_location=dev, weights_only=False)
    ema.ema.load_state_dict(ck_b["model_state_dict"])
    v_ev = eval_fullz_split(ema.ema, native_dir, val_subjs, dev, patch_xy=a.patch_xy, compute_msssim=True, save_preds_dir=out_dir / "val_preds", ts_masks_dir=ts_dir)
    (out_dir / "val_eval.json").write_text(json.dumps(v_ev, indent=2), encoding="utf-8")
    msg = f"[{a.exp_name} DONE] VAL MAE={v_ev['overall']['mae_hu']['mean']:.3f} PSNR={v_ev['overall']['psnr_body']['mean']:.3f} MSSSIM={v_ev['overall']['ms_ssim']['mean']:.4f}"
    if a.eval_test and test_subjs:
        t_ev = eval_fullz_split(ema.ema, native_dir, test_subjs, dev, patch_xy=a.patch_xy, compute_msssim=True, save_preds_dir=out_dir / "test_preds", ts_masks_dir=ts_dir)
        (out_dir / "test_eval.json").write_text(json.dumps(t_ev, indent=2), encoding="utf-8")
        msg += f" | TEST MAE={t_ev['overall']['mae_hu']['mean']:.3f}"
    print(msg, flush=True)


if __name__ == "__main__":
    main()
