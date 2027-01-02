#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_c2f_axial.py — Fast batch-4 multi-patient trainer for C2F-SA-ConvNeXt-2.5D.

Trains single-axial SA-ConvNeXt-2.5D conditioned on leak-free OOF whole-body Coarse3D-PhysNet prior!
- Clean unbiased loss: 0.75*L1 + 0.25*MAP-Shift_L1 + 0.45*Bone + 0.15*Zgrad + 0.10*SSIM + 0.10*MS
  + 0.02*VGG + 0.20*DS + 0.18*HardOAR_bnd + 0.20*OAR_mean + AnatPercept25D (0.015/0.0035).
  (ZERO mse_w positive drift, ZERO aggressive additive haze!)
- Zero monai dependency; runs cleanly on .venv_ts (torch 2.6.0+cu124, num_workers=0, 200-step ckpts).
- Supports BOTH 618-train/78-val ablation AND 5-fold all-774 CV (--fold_idx 0..4)!
- Dual inference evaluation at end: compares `tile384` vs `tight` (~8s/case full-FOV).
"""
from __future__ import annotations

import argparse
import copy
import faulthandler
import json
import math
import pathlib
import random
import sys
import time
from typing import Any, Dict, List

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
from c2f_saconvnext import C2F_SAConvNeXtUNetPP, HU_MIN, HU_RANGE, WIN1_RANGE, _pad_to_min_hw, predict_c2f_volume
from losses_v9 import AnatPerceptLossWrapper, oar_mean_hu_loss
from losses_v10 import hard_oar_boundary_loss, map_shift_l1_loss
from models.perceptual import VGGPerceptual, ssim_loss
from organ_vocab import NUM_CLASSES, remap_to_compact

BONE_01_THRESH = (200.0 - HU_MIN) / HU_RANGE


def masked_l1(p: torch.Tensor, g: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return ((p - g).abs() * m).sum() / m.sum().clamp(min=1.0)


def ms_loss(p: torch.Tensor, g: torch.Tensor, m: torch.Tensor, scales: tuple[int, ...] = (2, 4)) -> torch.Tensor:
    tot = p.new_zeros(())
    for s in scales:
        ps, gs, ms = F.avg_pool2d(p, s), F.avg_pool2d(g, s), F.avg_pool2d(m, s)
        tot = tot + (((ps - gs).abs() * ms).sum() / ms.sum().clamp(min=1.0))
    return tot / len(scales)


def mask_edge_trunc_2d(cb: np.ndarray, ct: np.ndarray, mk: np.ndarray) -> np.ndarray:
    out = (mk > 0.5).astype(np.float32)
    out[(ct <= -1000.0) & (cb > -500.0)] = 0.0
    return out


class FastEMA:
    def __init__(self, net: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(net).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)

    @torch.no_grad()
    def update(self, net: nn.Module) -> None:
        d = self.decay
        for pe, pm in zip(self.ema.parameters(), net.parameters()):
            pe.data.mul_(d).add_(pm.data, alpha=1.0 - d)
        for be, bm in zip(self.ema.buffers(), net.buffers()):
            be.data.copy_(bm.data)


def make_5fold_all774(split_path: pathlib.Path, seed: int = 42) -> List[List[str]]:
    sp = json.loads(split_path.read_text(encoding="utf-8"))
    all_subjs = sorted(set(sp["train"]) | set(sp["val"]) | set(sp["test"]))
    rng = random.Random(seed)
    strata: Dict[str, List[str]] = {}
    for s in all_subjs:
        strata.setdefault(s[1:4], []).append(s)
    folds: List[List[str]] = [[] for _ in range(5)]
    for k in sorted(strata):
        lst = sorted(strata[k]); rng.shuffle(lst)
        for i, s in enumerate(lst):
            folds[i % 5].append(s)
    return [sorted(f) for f in folds]


def upsample_coarse_to_native(p_c_f16: np.ndarray, target_dhw: tuple[int, int, int]) -> np.ndarray:
    t = torch.from_numpy(p_c_f16.astype(np.float32))[None, None]
    return F.interpolate(t, size=target_dhw, mode="trilinear", align_corners=False)[0, 0].numpy()


class C2FAxialDataset(Dataset):
    def __init__(
        self,
        native_dir: pathlib.Path,
        ts_dir: pathlib.Path,
        coarse_preds_dir: pathlib.Path,
        subjects: List[str],
        patch_xy: int = 384,
        augment: bool = True,
        prior_drop_p: float = 0.08,
    ):
        self.native_dir = native_dir
        self.ts_dir = ts_dir
        self.coarse_preds_dir = coarse_preds_dir
        self.patch_xy = int(patch_xy)
        self.augment = bool(augment)
        self.prior_drop_p = float(prior_drop_p)
        self.meta: Dict[str, dict] = {}
        self.items = []
        # Keep tiny (64x128x128 float16 = 2MB/case -> ~1.2GB total) coarse predictions in RAM!
        self.coarse_mem: Dict[str, np.ndarray] = {}
        for s in sorted(subjects):
            anat = s[1:3]
            p = native_dir / "train" / anat / f"{s}.npy"
            cp = coarse_preds_dir / f"{s}.npy"
            sp = ts_dir / anat / f"{s}.npz"
            if p.is_file() and cp.is_file():
                self.items.append((s, p, sp if sp.is_file() else None))
                self.coarse_mem[s] = np.load(cp)
                mp = native_dir / "meta" / anat / f"{s}.json"
                if mp.is_file():
                    self.meta[s] = json.loads(mp.read_text(encoding="utf-8"))
        if not self.items:
            raise RuntimeError("No paired native + coarse3d samples found!")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        subj, p, seg_p = self.items[idx]
        m = self.meta.get(subj, {})
        P = self.patch_xy
        half = 2

        arr = np.load(p, mmap_mode="r")
        try:
            _, D, H, W = arr.shape
            az = m.get("active_z") or list(range(D))
            zc = int(az[random.randrange(len(az))])
            z_idxs = [max(0, min(D - 1, z)) for z in range(zc - half, zc + half + 1)]
            w_cb = np.stack([np.array(arr[0, zi], dtype=np.float32) for zi in z_idxs], axis=0)
            w_ct = np.stack([np.array(arr[1, zi], dtype=np.float32) for zi in z_idxs], axis=0)
            w_mk = np.stack([(np.array(arr[2, zi], dtype=np.float32) > 0.5).astype(np.float32) for zi in z_idxs], axis=0)
            w_lmk = w_mk.copy()
            if len(az) > 4:
                edge_set = set(int(z) for z in az[:2]) | set(int(z) for z in az[-2:])
                for k, zi in enumerate(z_idxs):
                    if int(zi) in edge_set:
                        w_lmk[k] = mask_edge_trunc_2d(w_cb[k], w_ct[k], w_lmk[k])
        finally:
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()
            del arr

        # Fast exact trilinear slice sampling from cached (64, 128, 128) Coarse3D volume!
        pc_vol = torch.from_numpy(self.coarse_mem[subj].astype(np.float32))[None, None]
        # Sample only the 5 z coordinates via normalized grid (super fast, zero full-volume alloc!)
        zs_norm = (torch.tensor(z_idxs, dtype=torch.float32) + 0.5) / float(D) * 2.0 - 1.0
        ys_norm = (torch.arange(H, dtype=torch.float32) + 0.5) / float(H) * 2.0 - 1.0
        xs_norm = (torch.arange(W, dtype=torch.float32) + 0.5) / float(W) * 2.0 - 1.0
        gz, gy, gx = torch.meshgrid(zs_norm, ys_norm, xs_norm, indexing="ij")
        grid_s = torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)  # (1, 5, H, W, 3)
        w_pc = F.grid_sample(pc_vol, grid_s, mode="bilinear", padding_mode="border", align_corners=False)[0, 0].numpy()

        if seg_p is not None:
            seg_mid = remap_to_compact(np.load(seg_p)["seg"][zc])
        else:
            seg_mid = np.zeros((H, W), dtype=np.uint8)

        w_cb, _, _ = _pad_to_min_hw(w_cb, P, P, HU_MIN)
        w_ct, _, _ = _pad_to_min_hw(w_ct, P, P, HU_MIN)
        w_pc, _, _ = _pad_to_min_hw(w_pc, P, P, 0.0)
        w_mk, _, _ = _pad_to_min_hw(w_mk, P, P, 0.0)
        w_lmk, _, _ = _pad_to_min_hw(w_lmk, P, P, 0.0)
        seg_mid, _, _ = _pad_to_min_hw(seg_mid[None].astype(np.float32), P, P, 0.0)
        seg_mid = seg_mid[0].astype(np.uint8)
        _, Hp, Wp = w_cb.shape

        if Hp == P and Wp == P:
            y0 = x0 = 0
        else:
            mk_mid = w_mk[2] > 0.5
            if random.random() < 0.85 and np.any(mk_mid):
                ys, xs = np.nonzero(mk_mid)
                pick = random.randrange(len(ys))
                yc, xc = int(ys[pick]), int(xs[pick])
                y0 = max(0, min(Hp - P, yc - P // 2 + random.randint(-P // 4, P // 4)))
                x0 = max(0, min(Wp - P, xc - P // 2 + random.randint(-P // 4, P // 4)))
            else:
                y0 = random.randint(0, Hp - P)
                x0 = random.randint(0, Wp - P)

        cb_crop = torch.from_numpy(w_cb[:, y0:y0+P, x0:x0+P].copy())
        ct_crop = torch.from_numpy(w_ct[:, y0:y0+P, x0:x0+P].copy())
        pc_crop = torch.from_numpy(w_pc[:, y0:y0+P, x0:x0+P].copy())
        mk_crop = torch.from_numpy(w_mk[:, y0:y0+P, x0:x0+P].copy())
        lmk_crop = torch.from_numpy(w_lmk[:, y0:y0+P, x0:x0+P].copy())
        seg_crop = torch.from_numpy(seg_mid[y0:y0+P, x0:x0+P].astype(np.int64)).unsqueeze(0)

        cb_full = torch.clamp((cb_crop - HU_MIN) / HU_RANGE, 0.0, 1.0) * mk_crop
        ct01 = torch.clamp((ct_crop - HU_MIN) / HU_RANGE, 0.0, 1.0) * mk_crop
        pc01 = torch.clamp(pc_crop, 0.0, 1.0) * mk_crop

        shift_d, scale_f = 0.0, 1.0
        coarse_valid = 1.0
        if self.augment:
            if random.random() < 0.5:
                cb_full = cb_full.flip(-1); ct01 = ct01.flip(-1); pc01 = pc01.flip(-1)
                mk_crop = mk_crop.flip(-1); lmk_crop = lmk_crop.flip(-1); seg_crop = seg_crop.flip(-1)
            k_rot = random.randrange(4)
            if k_rot > 0 and random.random() < 0.35:
                cb_full = torch.rot90(cb_full, k_rot, (-2, -1))
                ct01 = torch.rot90(ct01, k_rot, (-2, -1))
                pc01 = torch.rot90(pc01, k_rot, (-2, -1))
                mk_crop = torch.rot90(mk_crop, k_rot, (-2, -1))
                lmk_crop = torch.rot90(lmk_crop, k_rot, (-2, -1))
                seg_crop = torch.rot90(seg_crop, k_rot, (-2, -1))
            if random.random() < 0.5:
                angle = random.uniform(-0.1745, 0.1745)
                sx, sy = random.uniform(0.90, 1.10), random.uniform(0.90, 1.10)
                tx, ty = random.uniform(-10.0, 10.0) / (P / 2.0), random.uniform(-10.0, 10.0) / (P / 2.0)
                ca, sa = math.cos(angle), math.sin(angle)
                theta = torch.tensor([[ca / sx, -sa / sy, tx], [sa / sx, ca / sy, ty]], dtype=torch.float32).unsqueeze(0)
                grid = F.affine_grid(theta, (1, 1, P, P), align_corners=False)
                cb_full = F.grid_sample(cb_full.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
                ct01 = F.grid_sample(ct01.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
                pc01 = F.grid_sample(pc01.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
                mk_crop = (F.grid_sample(mk_crop.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0) > 0.5).float()
                lmk_crop = (F.grid_sample(lmk_crop.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0) > 0.5).float()
                seg_crop = F.grid_sample(seg_crop.float().unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0).long()
                cb_full = cb_full * mk_crop; ct01 = ct01 * mk_crop; pc01 = pc01 * mk_crop
            if random.random() < 0.6:
                shift_d = random.uniform(-0.075, 0.075)
                cb_full = cb_full + shift_d
            if random.random() < 0.5:
                scale_f = random.uniform(0.88, 1.12)
                cb_full = cb_full * scale_f
            cb_full = torch.clamp(cb_full, 0.0, 1.0) * mk_crop
            # Prior robustness jitter/dropout so C2F stays sharp & never over-relies on Coarse3D!
            if random.random() < self.prior_drop_p:
                pc01 = torch.zeros_like(pc01)
                coarse_valid = 0.0
            elif random.random() < 0.25:
                pc01 = torch.clamp(pc01 + random.uniform(-0.015, 0.015), 0.0, 1.0) * mk_crop

        cb_w1 = torch.clamp(cb_full * (HU_RANGE / WIN1_RANGE), 0.0, 1.0) * mk_crop
        x = torch.cat([cb_w1, cb_full], dim=0)
        m_stack = torch.cat([mk_crop, mk_crop], dim=0)
        stats9 = m.get("vol_stats_full")
        if stats9 and len(stats9) == 9:
            vs_arr = np.array(stats9, dtype=np.float32)
            vs_arr[:8] = np.clip((vs_arr[:8] + shift_d) * scale_f, 0.0, 1.0)
            vs_arr[8] = np.float32(vs_arr[8] * abs(scale_f))
            vs = torch.from_numpy(vs_arr)
        else:
            vs = torch.zeros((9,), dtype=torch.float32)
        return {
            "x": x, "p_coarse": pc01, "m_stack": m_stack,
            "ct3": ct01[1:4].contiguous(), "mk3": lmk_crop[1:4].contiguous(),
            "cb_mid": cb_full[2:3].contiguous(), "seg_mid": seg_crop,
            "vol_stats": vs, "coarse_valid": torch.tensor(coarse_valid, dtype=torch.float32),
        }


@torch.no_grad()
def eval_c2f_split(
    net: C2F_SAConvNeXtUNetPP,
    native_dir: pathlib.Path,
    coarse_preds_dir: pathlib.Path,
    subjects: List[str],
    dev: torch.device,
    mode: str = "tight",
    save_preds_dir: pathlib.Path | None = None,
) -> Dict[str, Any]:
    net.eval()
    if save_preds_dir:
        save_preds_dir.mkdir(parents=True, exist_ok=True)
    maes, psnrs, zgs, bones, softs, lungs, dts = [], [], [], [], [], [], []
    cases = []
    for s in sorted(subjects):
        anat = s[1:3]
        arr = np.load(native_dir / "train" / anat / f"{s}.npy")
        cb_hu, gt_hu, mk_np = arr[0].astype(np.float32), arr[1].astype(np.float32), (arr[2] > 0.5).astype(np.float32)
        pc_nat = upsample_coarse_to_native(np.load(coarse_preds_dir / f"{s}.npy"), cb_hu.shape)
        t0 = time.perf_counter()
        pr_hu = predict_c2f_volume(net, cb_hu, pc_nat, mk_np, dev, mode=mode, amp_dtype=torch.float16, use_tta=True)
        dt = time.perf_counter() - t0
        if save_preds_dir:
            np.save(save_preds_dir / f"{s}.npy", pr_hu.astype(np.float32))
        m = mk_np > 0.5
        diff = pr_hu - gt_hu
        mae = float(np.abs(diff[m]).mean())
        mse = float((diff[m] ** 2).mean())
        psnr = float(10.0 * np.log10((HU_RANGE ** 2) / max(mse, 1e-6)))
        mz = m[1:] & m[:-1]
        zg = float(np.abs((pr_hu[1:] - pr_hu[:-1]) - (gt_hu[1:] - gt_hu[:-1]))[mz].mean())
        bm = m & (gt_hu >= 200.0); sm = m & (gt_hu >= -50.0) & (gt_hu < 200.0); lm = m & (gt_hu >= -600.0) & (gt_hu < -200.0)
        if bm.any(): bones.append(float(np.abs(diff[bm]).mean()))
        if sm.any(): softs.append(float(np.abs(diff[sm]).mean()))
        if lm.any(): lungs.append(float(np.abs(diff[lm]).mean()))
        maes.append(mae); psnrs.append(psnr); zgs.append(zg); dts.append(dt)
        cases.append({"subj": s, "anatomy": anat, "center": s[3:4], "mae_hu": mae, "psnr_body": psnr, "z_grad_mae_hu": zg, "infer_s": dt})
    return {
        "mode": mode,
        "overall": {
            "mae_hu": {"mean": float(np.mean(maes)), "std": float(np.std(maes))},
            "psnr_body": {"mean": float(np.mean(psnrs))},
            "z_grad_mae_hu": {"mean": float(np.mean(zgs))},
            "infer_seconds": {"mean": float(np.mean(dts))},
        },
        "by_tissue": {
            "bone": float(np.mean(bones)), "soft": float(np.mean(softs)),
            "lung": float(np.mean(lungs)) if lungs else float("nan"),
        },
        "cases": cases,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--coarse_preds_dir", default="exp_v10_top3_axial/_tmp/coarse3d_preds_618")
    ap.add_argument("--init_ckpt", default="exp_v9_rank6/checkpoints/exp92_saconvnext_axial/best_mae.pt")
    ap.add_argument("--teacher25d_ckpt", default="exp_v9_rank6/checkpoints/teacher_25d/best.pt")
    ap.add_argument("--split_file", default="splits/seed42_2025_ALL.json")
    ap.add_argument("--fold_idx", type=int, default=-1)
    ap.add_argument("--native_dir", default="data_hr/native_elx_org")
    ap.add_argument("--ts_dir", default="exp_v9_rank6/ts_masks")
    ap.add_argument("--patch_xy", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--num_steps", type=int, default=8000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--encoder_lr", type=float, default=1.5e-5)
    ap.add_argument("--new_lr", type=float, default=3.0e-4)
    ap.add_argument("--map_w", type=float, default=0.25)
    ap.add_argument("--hard_oar_w", type=float, default=0.18)
    ap.add_argument("--oar_mean_w", type=float, default=0.20)
    ap.add_argument("--anat_feat_w", type=float, default=0.015)
    ap.add_argument("--anat_logit_w", type=float, default=0.0035)
    ap.add_argument("--ema_decay", type=float, default=0.996)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--eval_test", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    native_dir, ts_dir, coarse_dir = ROOT / a.native_dir, ROOT / a.ts_dir, ROOT / a.coarse_preds_dir
    out_dir = ROOT / a.out_dir; out_dir.mkdir(parents=True, exist_ok=True)
    split_path = ROOT / a.split_file
    sp = json.loads(split_path.read_text(encoding="utf-8"))

    if a.fold_idx >= 0:
        folds = make_5fold_all774(split_path, seed=42)
        val_subjs = folds[a.fold_idx]
        train_subjs = sorted([s for k, f in enumerate(folds) if k != a.fold_idx for s in f])
        test_subjs = []
    else:
        train_subjs, val_subjs, test_subjs = sp["train"], sp["val"], sp["test"]

    use_pre = not (a.init_ckpt and (ROOT / a.init_ckpt).is_file())
    net = C2F_SAConvNeXtUNetPP(in_channels=10, out_channels=3, coarse_ch=5, n_windows=2, pretrained=use_pre, deep_sup=True).to(dev)
    if a.init_ckpt and (ROOT / a.init_ckpt).is_file():
        ck_i = torch.load(ROOT / a.init_ckpt, map_location="cpu", weights_only=False)
        miss, unexp = net.load_state_dict(ck_i.get("model_state_dict", ck_i), strict=False)
        print(f"[{a.exp_name}] Warm-started from {a.init_ckpt} (missing={len(miss)}, unexp={len(unexp)})", flush=True)

    teacher_loss = None
    if a.teacher25d_ckpt and (ROOT / a.teacher25d_ckpt).is_file():
        tck = torch.load(ROOT / a.teacher25d_ckpt, map_location=dev, weights_only=False)
        tnet = AnatPerceptNet25D(num_classes=int(tck.get("num_classes", NUM_CLASSES)), in_slices=3, pretrained=False).to(dev)
        tnet.load_state_dict(tck["model_state_dict"])
        teacher_loss = AnatPerceptLossWrapper(tnet, temp=2.0).to(dev)
    vgg = VGGPerceptual(win=(-1024.0, 2000.0)).to(dev)

    enc_ids = {id(p) for p in net.encoder.parameters()}
    new_ids = (
        {id(p) for p in net.coarse_bn_stem.parameters()}
        | {id(p) for p in net.coarse_enc_stem.parameters()}
        | {id(p) for p in net.coarse_fullres.parameters()}
        | {id(p) for p in net.coarse_gate.parameters()}
    )
    enc_p = [p for p in net.parameters() if id(p) in enc_ids and p.requires_grad]
    new_p = [p for p in net.parameters() if id(p) in new_ids and p.requires_grad]
    dec_p = [p for p in net.parameters() if id(p) not in enc_ids and id(p) not in new_ids and p.requires_grad]
    all_tr = enc_p + dec_p + new_p
    opt = torch.optim.AdamW([
        {"params": enc_p, "lr": a.encoder_lr},
        {"params": dec_p, "lr": a.lr},
        {"params": new_p, "lr": a.new_lr},
    ], weight_decay=1e-4)

    num_steps = 4 if a.smoke else a.num_steps
    def _lr_mult(s: int) -> float:
        if s < 300 and not a.smoke:
            return float(s + 1) / 300.0
        prog = float(s - min(s, 300)) / float(max(1, num_steps - 300))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    ema = FastEMA(net, a.ema_decay)

    print(f"[{a.exp_name}] Loading C2F dataset (train={len(train_subjs)}, val={len(val_subjs)})...", flush=True)
    ds = C2FAxialDataset(native_dir, ts_dir, coarse_dir, train_subjs, patch_xy=a.patch_xy, augment=True)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    step, best_mae, history = 0, float("inf"), []
    latest_p = out_dir / "latest.pt"
    if a.resume and latest_p.is_file() and not a.smoke:
        ck = torch.load(latest_p, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model_state_dict"]); ema.ema.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["opt_state_dict"]); sched.load_state_dict(ck["sched_state_dict"])
        step = int(ck["step"]); best_mae = float(ck.get("best_mae", best_mae)); history = list(ck.get("history", []))
        print(f"[{a.exp_name}] Resumed step {step}/{num_steps} (best={best_mae:.3f})", flush=True)

    cfg = {"arch": "c2f_sa_convnext", "in_channels": 10, "coarse_ch": 5, "out_channels": 3, "n_windows": 2}
    it = iter(dl); t_log = time.time(); loss_acc = 0.0
    net.train(); opt.zero_grad(set_to_none=True)

    while step < num_steps:
        sl = 0.0
        for _ in range(a.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl); batch = next(it)
            x = batch["x"].to(dev, non_blocking=True)
            pc_in = batch["p_coarse"].to(dev, non_blocking=True)
            ms = batch["m_stack"].to(dev, non_blocking=True)
            ct3 = batch["ct3"].to(dev, non_blocking=True)
            mk3 = batch["mk3"].to(dev, non_blocking=True)
            cb_mid = batch["cb_mid"].to(dev, non_blocking=True)
            seg_mid = batch["seg_mid"].to(dev, non_blocking=True)
            vs = batch["vol_stats"].to(dev, non_blocking=True)
            cv = batch["coarse_valid"].to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                pred, aux = net(x, p_coarse=pc_in, vol_stats=vs, mask_stack=ms, return_aux=True, coarse_valid=cv)
                pc = torch.clamp(pred.float(), 0.0, 1.0)
                gt_f, mk_f = ct3.float(), mk3.float()
                pc1, gt1, mk1 = pc[:, 1:2], gt_f[:, 1:2], mk_f[:, 1:2]

                l1 = masked_l1(pc, gt_f, mk_f)
                l_pix = ((1.0 - a.map_w) * l1 + a.map_w * map_shift_l1_loss(pc1, gt1, cb_mid, mk1)) if a.map_w > 0 else l1
                bm = mk_f * (gt_f >= BONE_01_THRESH).float()
                l_bone = masked_l1(pc, gt_f, bm) if bm.sum() >= 16.0 else l1.new_zeros(())
                m01 = mk_f[:, 0:1] * mk_f[:, 1:2]; m12 = mk_f[:, 1:2] * mk_f[:, 2:3]
                l_zg = 0.5 * (
                    (((pc[:, 1:2] - pc[:, 0:1]) - (gt_f[:, 1:2] - gt_f[:, 0:1])).abs() * m01).sum() / m01.sum().clamp(min=1.0)
                    + (((pc[:, 2:3] - pc[:, 1:2]) - (gt_f[:, 2:3] - gt_f[:, 1:2])).abs() * m12).sum() / m12.sum().clamp(min=1.0)
                )
                l_ssim = ssim_loss(pc1 * mk1, gt1 * mk1, mk1)
                l_ms = ms_loss(pc1, gt1, mk1)
                l_vgg = vgg(pc1 * mk1, gt1 * mk1)
                l_ds = sum(masked_l1(torch.clamp(aj.float(), 0.0, 1.0), gt_f, mk_f) for aj in aux) / max(1, len(aux))
                l_oar_b = hard_oar_boundary_loss(pc1, gt1, seg_mid, mk1) if a.hard_oar_w > 0 else l1.new_zeros(())
                l_oar_m = oar_mean_hu_loss(pc1, gt1, seg_mid, mk1) if a.oar_mean_w > 0 else l1.new_zeros(())
                if teacher_loss is not None and (a.anat_feat_w > 0 or a.anat_logit_w > 0):
                    l_af, l_al = teacher_loss(pc, gt_f, mk_f, logit_weight=a.anat_logit_w)
                else:
                    l_af = l_al = l1.new_zeros(())

                loss = (
                    l_pix + 0.45 * l_bone + 0.15 * l_zg + 0.10 * l_ssim + 0.10 * l_ms + 0.02 * l_vgg + 0.20 * l_ds
                    + a.hard_oar_w * l_oar_b + a.oar_mean_w * l_oar_m
                    + a.anat_feat_w * l_af + a.anat_logit_w * l_al
                ) / float(a.grad_accum)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step+1}")
            loss.backward(); sl += float(loss.item())

        torch.nn.utils.clip_grad_norm_(all_tr, 2.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step(); ema.update(net)
        step += 1; loss_acc += sl

        if step % 200 == 0 or a.smoke:
            denom = 1 if a.smoke else 200
            gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            wc_mean = float(torch.sigmoid(ema.ema.coarse_gate[-1].bias[:3]).mean().item())
            print(f"  [{a.exp_name} {step}/{num_steps}] loss={loss_acc/denom:.4f} w_c_b={wc_mean:.3f} vram={gb:.2f}GB ({time.time()-t_log:.1f}s)", flush=True)
            loss_acc = 0.0; t_log = time.time()

        if step % 200 == 0 and step % a.eval_every != 0 and step != num_steps and not a.smoke:
            tmp = latest_p.with_suffix(".tmp")
            torch.save({"step": step, "model_state_dict": net.state_dict(), "ema_state_dict": ema.ema.state_dict(),
                        "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(),
                        "best_mae": best_mae, "history": history, "args": cfg}, tmp)
            tmp.replace(latest_p)

        if (step % a.eval_every == 0 or step == num_steps) and not a.smoke:
            ev = eval_c2f_split(ema.ema, native_dir, coarse_dir, val_subjs, dev, mode="tight")
            v_mae = ev["overall"]["mae_hu"]["mean"]
            tag = ""
            if v_mae < best_mae:
                best_mae = v_mae
                tmp_b = (out_dir / "best_mae.pt").with_suffix(".tmp")
                torch.save({"step": step, "model_state_dict": ema.ema.state_dict(), "args": cfg, "val_mae": v_mae}, tmp_b)
                tmp_b.replace(out_dir / "best_mae.pt")
                tag = " *BEST*"
            history.append({"step": step, "val_mae": v_mae, "psnr": ev["overall"]["psnr_body"]["mean"],
                            "bone": ev["by_tissue"]["bone"], "soft": ev["by_tissue"]["soft"], "lung": ev["by_tissue"]["lung"]})
            tmp = latest_p.with_suffix(".tmp")
            torch.save({"step": step, "model_state_dict": net.state_dict(), "ema_state_dict": ema.ema.state_dict(),
                        "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(),
                        "best_mae": best_mae, "history": history, "args": cfg}, tmp)
            tmp.replace(latest_p)
            print(f"  [EVAL {step}] val MAE={v_mae:.3f} PSNR={ev['overall']['psnr_body']['mean']:.3f} Lung={ev['by_tissue']['lung']:.1f} Bone={ev['by_tissue']['bone']:.1f} Soft={ev['by_tissue']['soft']:.1f} dt={ev['overall']['infer_seconds']['mean']:.1f}s{tag}", flush=True)
            net.train()

    if a.smoke:
        print(f"[SMOKE_C2F_OK] vram={torch.cuda.max_memory_allocated()/(1024**3):.2f}GB", flush=True)
        return

    # Final dual-mode check: compare `tight` full-FOV vs `tile384` on val!
    ck_b = torch.load(out_dir / "best_mae.pt", map_location=dev, weights_only=False)
    ema.ema.load_state_dict(ck_b["model_state_dict"])
    ev_t = eval_c2f_split(ema.ema, native_dir, coarse_dir, val_subjs, dev, mode="tight", save_preds_dir=out_dir / "val_preds")
    ev_384 = eval_c2f_split(ema.ema, native_dir, coarse_dir, val_subjs, dev, mode="tile384")
    print(f"[DUAL MODE] tight={ev_t['overall']['mae_hu']['mean']:.3f} ({ev_t['overall']['infer_seconds']['mean']:.1f}s) | tile384={ev_384['overall']['mae_hu']['mean']:.3f} ({ev_384['overall']['infer_seconds']['mean']:.1f}s)", flush=True)
    if ev_384["overall"]["mae_hu"]["mean"] < ev_t["overall"]["mae_hu"]["mean"] - 0.15:
        ev_best = eval_c2f_split(ema.ema, native_dir, coarse_dir, val_subjs, dev, mode="tile384", save_preds_dir=out_dir / "val_preds")
    else:
        ev_best = ev_t
    (out_dir / "val_eval.json").write_text(json.dumps(ev_best, indent=2), encoding="utf-8")
    if a.eval_test and test_subjs:
        t_ev = eval_c2f_split(ema.ema, native_dir, coarse_dir, test_subjs, dev, mode=ev_best["mode"], save_preds_dir=out_dir / "test_preds")
        (out_dir / "test_eval.json").write_text(json.dumps(t_ev, indent=2), encoding="utf-8")
    print(f"[{a.exp_name} DONE] best_mode={ev_best['mode']} VAL MAE={ev_best['overall']['mae_hu']['mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
