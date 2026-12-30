#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_hr_25d_v9.py — Unified v9 Axial 2.5D trainer supporting:
  - `arch=seresnext`: Warm-start from frozen v8 `hr_25d_axial.pt` with STRICTLY FROZEN
    encoder 2D BN layers (`bn.eval()` + no grad on BN affine during FT) to avoid BN drift!
  - `arch=sa_convnext`: Train our novel Scale-Anchored ConvNeXt-Small UNet++ (`SA-ConvNeXt-2.5D`)
    with parallel 2D-BN ScaleAnchorPyramid + zero-init ScaleAnchorFiLM.
  - Both support differentiable `AnatPerceptNet25D` perceptual + organ-logit + OAR-boundary
    + OAR-mean-HU losses strictly from `618 Train` GT TotalSegmentator masks.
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
from torch.utils.data import DataLoader, Dataset

from anat_teacher import AnatPerceptNet25D
from losses_v9 import AnatPerceptLossWrapper, oar_boundary_l1_loss, oar_mean_hu_loss
from models.perceptual import VGGPerceptual, ssim_loss
from models.unetpp_enhanced import build_enhanced_model
from organ_vocab import CLASSES_TO_USE, NUM_CLASSES, remap_to_compact
from sa_convnext_25d import SAConvNeXtUNetPP
from scripts.eval_native_protocol import init_tissue_accum, load_native_case, score_native_case, summarize_native_results
from scripts.train_arch_exp import _save_latest, _worker_init_fn, masked_l1, ms_loss
from scripts.train_hr_25d import (
    BONE_01_THRESH,
    FastModelEMA,
    HU_MIN,
    HU_RANGE,
    WIN1_RANGE,
    _pad_to_min_hw,
    _tile_starts,
    compute_stats9_full,
    mask_edge_trunc_2d,
)


class NativeAxialV9Dataset(Dataset):
    """Same exact native sampling/augmentation as v8 + paired TotalSegmentator organ mask."""

    def __init__(self, native_dir: pathlib.Path, ts_dir: pathlib.Path, subjects: list[str], patch_xy: int = 384, augment: bool = True):
        self.native_dir = native_dir
        self.ts_dir = ts_dir
        self.patch_xy = int(patch_xy)
        self.augment = bool(augment)
        self.meta = json.loads((native_dir / "meta.json").read_text(encoding="utf-8")) if (native_dir / "meta.json").is_file() else {}
        self.items = []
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
            raise RuntimeError("No native volumes found!")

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
            zc = int(az[int(torch.randint(0, len(az), (1,)).item())])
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

        if seg_p is not None:
            seg_vol = np.load(seg_p)["seg"]
            seg_mid = remap_to_compact(seg_vol[zc])
        else:
            seg_mid = np.zeros((H, W), dtype=np.uint8)

        w_cb, _, _ = _pad_to_min_hw(w_cb, P, P, HU_MIN)
        w_ct, _, _ = _pad_to_min_hw(w_ct, P, P, HU_MIN)
        w_mk, _, _ = _pad_to_min_hw(w_mk, P, P, 0.0)
        w_lmk, _, _ = _pad_to_min_hw(w_lmk, P, P, 0.0)
        seg_mid, _, _ = _pad_to_min_hw(seg_mid[None].astype(np.float32), P, P, 0.0)
        seg_mid = seg_mid[0].astype(np.uint8)
        _, Hp, Wp = w_cb.shape

        if Hp == P and Wp == P:
            y0 = x0 = 0
        else:
            mk_mid = w_mk[2] > 0.5
            if float(torch.rand(1).item()) < 0.85 and np.any(mk_mid):
                ys, xs = np.nonzero(mk_mid)
                pick = int(torch.randint(0, len(ys), (1,)).item())
                yc, xc = int(ys[pick]), int(xs[pick])
                y0 = max(0, min(Hp - P, yc - P // 2 + int(torch.randint(-P // 4, P // 4 + 1, (1,)).item())))
                x0 = max(0, min(Wp - P, xc - P // 2 + int(torch.randint(-P // 4, P // 4 + 1, (1,)).item())))
            else:
                y0 = int(torch.randint(0, Hp - P + 1, (1,)).item())
                x0 = int(torch.randint(0, Wp - P + 1, (1,)).item())

        cb_crop = torch.from_numpy(w_cb[:, y0:y0+P, x0:x0+P].copy())
        ct_crop = torch.from_numpy(w_ct[:, y0:y0+P, x0:x0+P].copy())
        mk_crop = torch.from_numpy(w_mk[:, y0:y0+P, x0:x0+P].copy())
        lmk_crop = torch.from_numpy(w_lmk[:, y0:y0+P, x0:x0+P].copy())
        seg_crop = torch.from_numpy(seg_mid[y0:y0+P, x0:x0+P].astype(np.int64)).unsqueeze(0)

        cb_full = torch.clamp((cb_crop - HU_MIN) / HU_RANGE, 0.0, 1.0) * mk_crop
        ct01 = torch.clamp((ct_crop - HU_MIN) / HU_RANGE, 0.0, 1.0) * mk_crop

        shift_d = 0.0
        scale_f = 1.0
        if self.augment:
            if random.random() < 0.5:
                cb_full = cb_full.flip(-1); ct01 = ct01.flip(-1); mk_crop = mk_crop.flip(-1); lmk_crop = lmk_crop.flip(-1); seg_crop = seg_crop.flip(-1)
            k_rot = random.randrange(4)
            if k_rot > 0 and random.random() < 0.35:
                cb_full = torch.rot90(cb_full, k_rot, (-2, -1))
                ct01 = torch.rot90(ct01, k_rot, (-2, -1))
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
                mk_crop = (F.grid_sample(mk_crop.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0) > 0.5).float()
                lmk_crop = (F.grid_sample(lmk_crop.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0) > 0.5).float()
                seg_crop = F.grid_sample(seg_crop.float().unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0).long()
                cb_full = cb_full * mk_crop
                ct01 = ct01 * mk_crop
            if random.random() < 0.6:
                shift_d = random.uniform(-0.075, 0.075)
                cb_full = cb_full + shift_d
            if random.random() < 0.5:
                scale_f = random.uniform(0.88, 1.12)
                cb_full = cb_full * scale_f
            cb_full = torch.clamp(cb_full, 0.0, 1.0) * mk_crop

        cb_w1 = torch.clamp(cb_full * (HU_RANGE / WIN1_RANGE), 0.0, 1.0) * mk_crop
        x = torch.cat([cb_w1, cb_full], dim=0)
        m_stack = torch.cat([mk_crop, mk_crop], dim=0)
        # Compute fast 9-dim stats directly from cached full-volume meta and align with intensity aug
        stats9 = m.get("vol_stats_full")
        if stats9 and len(stats9) == 9:
            vs_arr = np.array(stats9, dtype=np.float32)
            vs_arr[:8] = np.clip((vs_arr[:8] + shift_d) * scale_f, 0.0, 1.0)
            vs_arr[8] = np.float32(vs_arr[8] * abs(scale_f))
            vs = torch.from_numpy(vs_arr)
        else:
            vals = cb_full[mk_crop > 0.5].numpy()
            if vals.size >= 16:
                qs = np.percentile(vals, [5, 10, 25, 50, 75, 90, 95]).astype(np.float32)
                vs = torch.from_numpy(np.concatenate([qs, [vals.mean(), vals.std()]]).astype(np.float32))
            else:
                vs = torch.zeros((9,), dtype=torch.float32)
        return {
            "x": x, "m_stack": m_stack,
            "ct3": ct01[1:4].contiguous(), "mk3": lmk_crop[1:4].contiguous(),
            "seg_mid": seg_crop, "vol_stats": vs,
        }


def freeze_encoder_bn(net: nn.Module) -> int:
    """Strictly freeze all BatchNorm2d inside `encoder` (or `anchor_pyr`) to prevent running-stat drift."""
    n = 0
    for name, mod in net.named_modules():
        if isinstance(mod, nn.BatchNorm2d) and (name.startswith("encoder") or name.startswith("motion_gate")):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            n += 1
    return n


@torch.no_grad()
def eval_axial_split(
    net: nn.Module,
    native_dir: pathlib.Path,
    subjects: list[str],
    device: torch.device,
    patch_xy: int = 384,
    stride_xy: int = 192,
    tile_batch: int = 8,
    tta: bool = True,
    compute_msssim: bool = False,
    save_preds_dir: pathlib.Path | None = None,
    ts_masks_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    from eval_v9_suite import compute_oar_and_wepl_proxies
    net.eval()
    if save_preds_dir:
        save_preds_dir.mkdir(parents=True, exist_ok=True)
    t_accum = init_tissue_accum()
    rows = []
    oar_rows = []
    half = 2
    P = patch_xy
    c1 = np.clip(np.hanning(P + 2)[1:-1], 0.05, 1.0).astype(np.float32)
    blend_w = np.outer(c1, c1).astype(np.float32)
    z_wts = (0.25, 0.50, 0.25)

    for s in sorted(subjects):
        anat = s[1:3]
        cb_hu, gt_hu, mk_np = load_native_case(native_dir / "train" / anat / f"{s}.npy")
        D, H, W = cb_hu.shape
        az = [z for z in range(D) if np.any(mk_np[z] > 0.5)]
        if not az:
            continue
        vs = torch.from_numpy(compute_stats9_full(cb_hu, mk_np)).float().to(device).unsqueeze(0)
        cb_pad, pt, pl = _pad_to_min_hw(cb_hu, P, P, HU_MIN)
        mk_pad, _, _ = _pad_to_min_hw(mk_np, P, P, 0.0)
        _, Hp, Wp = cb_pad.shape
        cb_full = np.clip((cb_pad - HU_MIN) / HU_RANGE, 0.0, 1.0).astype(np.float32) * mk_pad
        cb_w1 = np.clip(cb_full * (HU_RANGE / WIN1_RANGE), 0.0, 1.0).astype(np.float32) * mk_pad

        ys, xs = _tile_starts(Hp, P, stride_xy), _tile_starts(Wp, P, stride_xy)
        pred_acc = np.zeros((D, Hp, Wp), dtype=np.float32)
        wt_acc = np.zeros((D, Hp, Wp), dtype=np.float32)
        bx, bm, tmeta = [], [], []

        def _flush():
            if not bx:
                return
            xb = torch.stack(bx, 0).to(device, non_blocking=True)
            mb = torch.stack(bm, 0).to(device, non_blocking=True)
            vsb = vs.expand(xb.shape[0], -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p = torch.clamp(net(xb, vol_stats=vsb, mask_stack=mb).float(), 0.0, 1.0)
                if tta:
                    pf = torch.clamp(net(xb.flip(-1), vol_stats=vsb, mask_stack=mb.flip(-1)).float(), 0.0, 1.0)
                    p = 0.5 * (p + pf.flip(-1))
            p_np = p.cpu().numpy()
            for out_p, (zc, y0, x0) in zip(p_np, tmeta):
                for ki, dz in enumerate((-1, 0, 1)):
                    zt = zc + dz
                    if 0 <= zt < D:
                        zw = z_wts[ki] * blend_w
                        pred_acc[zt, y0:y0+P, x0:x0+P] += out_p[ki] * zw
                        wt_acc[zt, y0:y0+P, x0:x0+P] += zw
            bx.clear(); bm.clear(); tmeta.clear()

        for zc in range(max(0, az[0] - 1), min(D - 1, az[-1] + 1) + 1):
            z_idxs = [max(0, min(D - 1, zz)) for zz in range(zc - half, zc + half + 1)]
            sl_w1, sl_w2, sl_mk = cb_w1[z_idxs], cb_full[z_idxs], mk_pad[z_idxs]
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
        pr_hu = np.where(mk_np > 0.5, (pred_acc / np.maximum(wt_acc, 1e-6))[:, pt:pt+H, pl:pl+W] * HU_RANGE + HU_MIN, HU_MIN).astype(np.float32)
        if save_preds_dir:
            np.save(save_preds_dir / f"{s}.npy", pr_hu.astype(np.float32))
        rows.append(score_native_case(gt_hu, pr_hu, mk_np, s, anat, 0.0, t_accum, compute_msssim=compute_msssim))
        if ts_masks_dir is not None:
            gp = ts_masks_dir / anat / f"{s}.npz"
            if gp.is_file():
                gt_seg = np.load(gp)["seg"].astype(np.uint8)
                oar_rows.append(compute_oar_and_wepl_proxies(pr_hu, gt_hu, mk_np, gt_seg, anat))
    out = summarize_native_results("eval_axial", rows, t_accum)
    if oar_rows:
        out["oar_proxies"] = {
            k: float(np.nanmean([r[k] for r in oar_rows]))
            for k in ("oar_bnd_mae_hu", "oar_mean_hu_err", "beam_wepl_mm")
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--arch", choices=["seresnext", "sa_convnext"], required=True)
    ap.add_argument("--init_ckpt", default="", help="Optional warm-start checkpoint for seresnext FT")
    ap.add_argument("--freeze_enc_bn", type=int, default=1)
    ap.add_argument("--teacher25d_ckpt", default="", help="Optional frozen AnatPerceptNet25D best.pt")
    ap.add_argument("--split_file", default="splits/seed42_2025_ALL.json")
    ap.add_argument("--native_dir", default="data_hr/native_elx_org")
    ap.add_argument("--ts_dir", default="exp_v9_rank6/ts_masks")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_steps", type=int, default=8000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--encoder_lr", type=float, default=1.5e-5)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--anat_feat_w", type=float, default=0.12)
    ap.add_argument("--anat_logit_w", type=float, default=0.08)
    ap.add_argument("--oar_bnd_w", type=float, default=0.25)
    ap.add_argument("--oar_mean_w", type=float, default=0.15)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--eval_test", type=int, default=0, help="Strict blind-test hygiene: 0 during exploration")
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
            "backbone": "seresnext50_32x4d", "in_channels": 10, "out_channels": 3, "n_windows": 2,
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
        cfg = {"arch": "sa_convnext", "backbone": "convnext_small.fb_in22k_ft_in1k_384", "in_channels": 10, "out_channels": 3, "n_windows": 2}

    print(f"[{a.exp_name}] arch={a.arch} params={sum(p.numel() for p in net.parameters()):,}", flush=True)

    teacher_loss = None
    if a.teacher25d_ckpt and (ROOT / a.teacher25d_ckpt).is_file():
        tck = torch.load(ROOT / a.teacher25d_ckpt, map_location=dev, weights_only=False)
        tnet = AnatPerceptNet25D(num_classes=int(tck.get("num_classes", NUM_CLASSES)), in_slices=3, pretrained=False).to(dev)
        tnet.load_state_dict(tck["model_state_dict"])
        teacher_loss = AnatPerceptLossWrapper(tnet, temp=2.0).to(dev)
        print(f"[{a.exp_name}] Loaded frozen AnatPerceptNet25D (val_dice={tck.get('val_dice', 0):.4f})", flush=True)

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

    ds = NativeAxialV9Dataset(native_dir, ts_dir, split["train"], patch_xy=384, augment=True)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                    pin_memory=True, persistent_workers=(a.num_workers > 0), prefetch_factor=2 if a.num_workers > 0 else None,
                    drop_last=True, worker_init_fn=_worker_init_fn if a.num_workers > 0 else None)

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
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl); batch = next(it)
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
                m01 = mk_f[:, 0:1] * mk_f[:, 1:2]
                m12 = mk_f[:, 1:2] * mk_f[:, 2:3]
                l_zg = 0.5 * (
                    (((pc[:, 1:2] - pc[:, 0:1]) - (gt_f[:, 1:2] - gt_f[:, 0:1])).abs() * m01).sum() / m01.sum().clamp(min=1.0)
                    + (((pc[:, 2:3] - pc[:, 1:2]) - (gt_f[:, 2:3] - gt_f[:, 1:2])).abs() * m12).sum() / m12.sum().clamp(min=1.0)
                )
                pc1, gt1, mk1 = pc[:, 1:2], gt_f[:, 1:2], mk_f[:, 1:2]
                l_ssim = ssim_loss(pc1 * mk1, gt1 * mk1, mk1)
                l_ms = ms_loss(pc1, gt1, mk1)
                l_vgg = vgg(pc1 * mk1, gt1 * mk1)
                l_ds = sum(masked_l1(torch.clamp(aj.float(), 0.0, 1.0), gt_f, mk_f) for aj in aux) / max(1, len(aux)) if aux else l1.new_zeros(())

                # Anatomical-Perceptual & OAR-DVH Losses
                l_oar_b = oar_boundary_l1_loss(pc1, gt1, seg_mid, mk1, is_3d=False) if a.oar_bnd_w > 0 else l1.new_zeros(())
                l_oar_m = oar_mean_hu_loss(pc1, gt1, seg_mid, mk1) if a.oar_mean_w > 0 else l1.new_zeros(())
                if teacher_loss is not None and (a.anat_feat_w > 0 or a.anat_logit_w > 0):
                    l_af, l_al = teacher_loss(pc, gt_f, mk_f, logit_weight=a.anat_logit_w)
                else:
                    l_af = l_al = l1.new_zeros(())

                loss = (
                    l1 + 0.50 * l_bone + 0.15 * l_zg + 0.10 * l_ssim + 0.10 * l_ms + 0.02 * l_vgg + 0.20 * l_ds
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

        if step % 200 == 0 or (a.smoke and step in (1, 5, 10)):
            denom = 1 if a.smoke else 200
            print(f"  [{a.exp_name} {step}/{num_steps}] loss={loss_acc/denom:.4f} lr={opt.param_groups[1]['lr']:.2e} ({time.time()-t_log:.1f}s)", flush=True)
            loss_acc = 0.0; t_log = time.time()

        # Also save per-anatomy & soft-tissue metrics cleanly in history
        if (step % a.eval_every == 0 or step == num_steps) and not a.smoke:
            ev = eval_axial_split(ema.ema, native_dir, split["val"], dev, compute_msssim=False, ts_masks_dir=ts_dir)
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
            # Fast 1-slice physical scale-response sanity check at every eval checkpoint
            sc_hu = float("nan")
            try:
                ema.ema.eval()
                s0 = sorted(split["val"])[0]
                cb0, _, mk0 = load_native_case(native_dir / "train" / s0[1:3] / f"{s0}.npy")
                d0 = cb0.shape[0]
                zc0 = d0 // 2
                zs0 = [max(0, min(d0 - 1, z)) for z in range(zc0 - 2, zc0 + 3)]
                cb_p, _, _ = _pad_to_min_hw(cb0[zs0], 384, 384, HU_MIN)
                mk_p, _, _ = _pad_to_min_hw(mk0[zs0], 384, 384, 0.0)
                cb_p = cb_p[:, :384, :384]; mk_p = mk_p[:, :384, :384]
                c_f = np.clip((cb_p - HU_MIN) / HU_RANGE, 0.0, 1.0).astype(np.float32) * mk_p
                c_1 = np.clip(c_f * (HU_RANGE / WIN1_RANGE), 0.0, 1.0).astype(np.float32) * mk_p
                xb0 = torch.from_numpy(np.concatenate([c_1, c_f], 0)).unsqueeze(0).to(dev)
                mb0 = torch.from_numpy(np.concatenate([mk_p, mk_p], 0)).unsqueeze(0).to(dev)
                vs0 = torch.from_numpy(compute_stats9_full(cb0, mk0)).float().to(dev).unsqueeze(0)
                with torch.no_grad():
                    p10 = torch.clamp(ema.ema(xb0, vol_stats=vs0, mask_stack=mb0).float(), 0.0, 1.0)
                    p20 = torch.clamp(ema.ema(torch.clamp(xb0 * 1.5, 0.0, 1.0) * mb0, vol_stats=vs0, mask_stack=mb0).float(), 0.0, 1.0)
                    sc_hu = float(((p20[:, 1:2] - p10[:, 1:2]).abs() * mb0[:, 1:2]).sum() / mb0[:, 1:2].sum().clamp(min=1.0) * HU_RANGE)
            except Exception:
                pass
            history[-1]["scale_1.5x_hu"] = sc_hu
            _save_latest(latest_p, {"step": step, "model_state_dict": net.state_dict(), "ema_state_dict": ema.ema.state_dict(),
                                    "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(),
                                    "best_mae": best_mae, "history": history, "args": cfg})
            print(f"  [EVAL {step}] val MAE={v_mae:.3f} Bone={v_bone:.2f} Soft={v_soft:.2f} OAR_bnd={v_ob:.2f} OAR_mean={v_om:.2f} scale1.5x={sc_hu:.2f}HU (best={best_mae:.3f}){tag}", flush=True)

    if a.smoke:
        # Verify physical scale response (1.5x test) on SA-ConvNeXt / SE-ResNeXt!
        net.eval()
        xb = x[:1].clone()
        mb = ms[:1].clone()
        vsb = vs[:1].clone()
        with torch.no_grad():
            r1 = net(xb, vol_stats=vsb, mask_stack=mb).float()
            r2 = net(torch.clamp(xb * 1.5, 0.0, 1.0) * mb, vol_stats=vsb, mask_stack=mb).float()
            p1, p2 = torch.clamp(r1, 0.0, 1.0), torch.clamp(r2, 0.0, 1.0)
            m_c = mb[:, 1:2]
            denom_c = m_c.sum().clamp(min=1.0)
            raw_hu = float(((r2[:, 1:2] - r1[:, 1:2]).abs() * m_c).sum() / denom_c * HU_RANGE)
            diff_hu = float(((p2[:, 1:2] - p1[:, 1:2]).abs() * m_c).sum() / denom_c * HU_RANGE)
        print(f"[SMOKE_V9_OK] arch={a.arch} raw_1.5x_resp={raw_hu:.2f} HU | clamped_1.5x_resp={diff_hu:.2f} HU (>10 HU means NO scale blindness!)", flush=True)
        return

    # Save val_preds (and test_preds only when --eval_test 1 for Phase 4 promotion gate)
    ck_b = torch.load(out_dir / "best_mae.pt", map_location=dev, weights_only=False)
    ema.ema.load_state_dict(ck_b["model_state_dict"])
    v_ev = eval_axial_split(ema.ema, native_dir, split["val"], dev, compute_msssim=True, save_preds_dir=out_dir / "val_preds", ts_masks_dir=ts_dir)
    (out_dir / "val_eval.json").write_text(json.dumps(v_ev, indent=2), encoding="utf-8")
    msg = f"[{a.exp_name} DONE] VAL MAE={v_ev['overall']['mae_hu']['mean']:.3f}"
    if a.eval_test:
        t_ev = eval_axial_split(ema.ema, native_dir, split["test"], dev, compute_msssim=True, save_preds_dir=out_dir / "test_preds", ts_masks_dir=ts_dir)
        (out_dir / "test_eval.json").write_text(json.dumps(t_ev, indent=2), encoding="utf-8")
        msg += f" | TEST MAE={t_ev['overall']['mae_hu']['mean']:.3f}"
    print(msg, flush=True)


if __name__ == "__main__":
    main()
