#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_anatgate_3d_refiner.py — Uncertainty-Gated Multi-View 3D Refiner with
3D Anatomical Perceptual, Organ-Boundary, and OAR-Mean-HU Supervision.

Supports ANY number of input views (3-view v8/v9, 6-view heterogeneous SE-ResNeXt + SA-ConvNeXt,
or multi-fold ensembles). Computes explicit cross-view epistemic uncertainty (`std` and `range`),
gates residual correction smoothly via uncertainty, and starts identically at per-anatomy optimal
static fusion weights.
"""
from __future__ import annotations

import argparse
import json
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

from anat_teacher import AnatPerceptNet25D, AnatPerceptNet3D
from losses_v9 import AnatPerceptLossWrapper, oar_boundary_l1_loss, oar_mean_hu_loss
from models.perceptual import soft_window_01, ssim_loss
from organ_vocab import NUM_CLASSES, remap_to_compact
from scripts.eval_native_protocol import (
    init_tissue_accum,
    load_native_case,
    score_native_case,
    summarize_native_results,
)
from scripts.train_3d_blender import ResConv3dBlock, _grad3d_and_zgrad, _make_3d_blend_window, _stratified_5folds
from scripts.train_arch_exp import _save_latest, masked_l1
from scripts.train_hr_25d import BONE_01_THRESH, HU_MIN, HU_RANGE, WIN1_RANGE, _tile_starts, clean_z_edge_loss_mask
from scripts.train_hr_3d import _pad_3d_min

ANAT_ORDER = ("AB", "HN", "TH")
ANAT_TO_IDX = {"AB": 0, "HN": 1, "TH": 2}


def region_to_onehot(region: str) -> np.ndarray:
    v = np.zeros((3,), dtype=np.float32)
    idx = ANAT_TO_IDX.get(str(region).strip().upper())
    if idx is not None:
        v[idx] = 1.0
    return v


def _weights_to_log(w: list[float] | tuple[float, ...]) -> np.ndarray:
    arr = np.clip(np.array(w, dtype=np.float32), 0.02, 0.90)
    arr = arr / arr.sum()
    return np.log(arr).astype(np.float32)


def _optimize_simplex_weights(gt_list: list[np.ndarray], views_list: list[list[np.ndarray]], steps: int = 200) -> list[float]:
    """Fast GPU/CPU projected gradient optimization of convex fusion weights for N views."""
    n_v = len(views_list[0])
    # Subsample up to 200k voxels across cases for speed
    rng = np.random.default_rng(42)
    g_s, v_s = [], [[] for _ in range(n_v)]
    per_case = max(2000, 300000 // max(1, len(gt_list)))
    for gt, vs in zip(gt_list, views_list):
        m = gt.size
        idx = rng.choice(m, size=min(m, per_case), replace=False) if m > per_case else slice(None)
        g_s.append(gt[idx])
        for j in range(n_v):
            v_s[j].append(vs[j][idx])
    G = torch.from_numpy(np.concatenate(g_s, axis=0)).float()
    V = torch.stack([torch.from_numpy(np.concatenate(v_s[j], axis=0)).float() for j in range(n_v)], dim=0)
    if torch.cuda.is_available():
        G = G.cuda()
        V = V.cuda()
    logits = torch.zeros((n_v,), device=G.device, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        w = F.softmax(logits, dim=0)
        pred = torch.tensordot(w, V, dims=([0], [0]))
        loss = (pred - G).abs().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return [float(x) for x in F.softmax(logits, dim=0).cpu().numpy()]


class AnatGate3DRefiner(nn.Module):
    """Multi-scale uncertainty-gated 3D adaptive blender + residual refiner (~1.05M params).

    Inputs: [V view preds (0..1), std_view, range_view, cb_win1, cb_win2, mk] -> (V + 5) channels.
    Zero-init fusion logits start identically at per-anatomy optimal static weights.
    Uncertainty gate scales residual correction smoothly between [0.035, 0.095] based on cross-view std.
    """

    def __init__(
        self,
        n_views: int,
        w_init: list[float],
        w_init_by_anat: dict[str, list[float]] | None = None,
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
        rows = []
        for an in ANAT_ORDER:
            if w_init_by_anat and an in w_init_by_anat:
                rows.append(_weights_to_log(w_init_by_anat[an]))
            else:
                rows.append(g_log.copy())
        self.register_buffer("logits_init_by_anat", torch.from_numpy(np.stack(rows, axis=0)))

        in_ch = n_views + 5  # views + std + range + w1 + w2 + mk
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 3  # 24, 48, 72
        self.e1 = ResConv3dBlock(in_ch, c1)
        self.e2 = ResConv3dBlock(c1, c2)
        self.bot = ResConv3dBlock(c2, c3)
        self.reg_bot = nn.Linear(3, c3, bias=False)
        self.reg_d1 = nn.Linear(3, c1, bias=False)
        nn.init.zeros_(self.reg_bot.weight)
        nn.init.zeros_(self.reg_d1.weight)

        self.d2 = ResConv3dBlock(c3 + c2, c2)
        self.d1 = ResConv3dBlock(c2 + c1, c1)
        # Head: n_views logits + 1 residual
        self.head = nn.Conv3d(c1, n_views + 1, 1, bias=True)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # Uncertainty gate from std & range (2 ch) -> [0, 1]
        self.unc_gate = nn.Sequential(
            nn.Conv3d(2, 8, 3, padding=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv3d(8, 1, 1, bias=True),
        )
        nn.init.zeros_(self.unc_gate[-1].weight)
        nn.init.constant_(self.unc_gate[-1].bias, -1.0)

    def forward(
        self,
        views: torch.Tensor,      # (B, V, D, H, W)
        cb_w1: torch.Tensor,      # (B, 1, D, H, W)
        cb_w2: torch.Tensor,      # (B, 1, D, H, W)
        mk: torch.Tensor,         # (B, 1, D, H, W)
        region_oh: torch.Tensor,  # (B, 3)
    ) -> torch.Tensor:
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
        fused = (wts * views).sum(dim=1, keepdim=True) + delta
        return torch.clamp(fused, 0.0, 1.0)


def _load_bundle(
    native_dir: pathlib.Path,
    ts_dir: pathlib.Path,
    view_dirs: list[pathlib.Path],
    sub_dir: str,
    subj: str,
) -> dict[str, Any]:
    anat = subj[1:3]
    cb_hu, gt_hu, mk_np = load_native_case(native_dir / "train" / anat / f"{subj}.npy")
    v_list = []
    for vd in view_dirs:
        p = np.load(vd / sub_dir / f"{subj}.npy").astype(np.float32)
        v_list.append((np.clip((p - HU_MIN) / HU_RANGE, 0.0, 1.0) * mk_np).astype(np.float16))
    views_stack = np.stack(v_list, axis=0)  # (V, D, H, W)
    cb_w2 = (np.clip((cb_hu - HU_MIN) / HU_RANGE, 0.0, 1.0) * mk_np).astype(np.float16)
    cb_w1 = (np.clip((cb_hu + 1024.0) / WIN1_RANGE, 0.0, 1.0) * mk_np).astype(np.float16)
    gt01 = (np.clip((gt_hu - HU_MIN) / HU_RANGE, 0.0, 1.0) * mk_np).astype(np.float16)
    mk01 = (mk_np > 0.5).astype(np.float16)
    active_z = np.flatnonzero((mk_np > 0.5).any(axis=(1, 2)))
    lmk01 = clean_z_edge_loss_mask(cb_hu, gt_hu, mk_np, active_z, edge_k=2).astype(np.float16)
    seg_p = ts_dir / anat / f"{subj}.npz"
    seg_c = remap_to_compact(np.load(seg_p)["seg"]).astype(np.uint8) if seg_p.is_file() else np.zeros_like(mk_np, dtype=np.uint8)
    return {
        "subj": subj, "anat": anat, "region_oh": region_to_onehot(anat),
        "gt_hu": gt_hu, "mk_np": mk_np,
        "views": views_stack, "cb_w1": cb_w1, "cb_w2": cb_w2,
        "gt01": gt01, "mk01": mk01, "lmk01": lmk01, "seg": seg_c,
    }


def _sample_batch(cases: list[dict[str, Any]], bs: int, pz: int = 32, pxy: int = 160, noise: float = 0.004):
    vs, w1s, w2s, gts, mks, lmks, segs, regs = [], [], [], [], [], [], [], []
    for _ in range(bs):
        c = cases[random.randrange(len(cases))]
        Dp, Hp, Wp = c["mk01"].shape
        pd, ph, pw = max(0, pz - Dp), max(0, pxy - Hp), max(0, pxy - Wp)
        if pd or ph or pw:
            ptd, pth, ptw = pd // 2, ph // 2, pw // 2
            pad3 = ((ptd, pd - ptd), (pth, ph - pth), (ptw, pw - ptw))
            pad4 = ((0, 0),) + pad3
            views = np.pad(c["views"], pad4, mode="constant", constant_values=0.0)
            cb1 = np.pad(c["cb_w1"], pad3, mode="constant", constant_values=0.0)
            cb2 = np.pad(c["cb_w2"], pad3, mode="constant", constant_values=0.0)
            gt = np.pad(c["gt01"], pad3, mode="constant", constant_values=0.0)
            mk = np.pad(c["mk01"], pad3, mode="constant", constant_values=0.0)
            lmk = np.pad(c["lmk01"], pad3, mode="constant", constant_values=0.0)
            seg = np.pad(c["seg"], pad3, mode="constant", constant_values=0)
        else:
            views, cb1, cb2, gt, mk, lmk, seg = c["views"], c["cb_w1"], c["cb_w2"], c["gt01"], c["mk01"], c["lmk01"], c["seg"]

        Dp, Hp, Wp = mk.shape
        fg = np.argwhere(mk > 0.5) if random.random() < 0.85 else np.empty((0, 3))
        if len(fg) > 0:
            zc, yc, xc = fg[random.randrange(len(fg))]
            z0 = max(0, min(Dp - pz, int(zc) - pz // 2 + random.randint(-pz // 4, pz // 4)))
            y0 = max(0, min(Hp - pxy, int(yc) - pxy // 2 + random.randint(-pxy // 4, pxy // 4)))
            x0 = max(0, min(Wp - pxy, int(xc) - pxy // 2 + random.randint(-pxy // 4, pxy // 4)))
        else:
            z0, y0, x0 = random.randint(0, Dp - pz), random.randint(0, Hp - pxy), random.randint(0, Wp - pxy)

        sl = (slice(z0, z0 + pz), slice(y0, y0 + pxy), slice(x0, x0 + pxy))
        vt = torch.from_numpy(views[(slice(None),) + sl].astype(np.float32))
        w1t = torch.from_numpy(cb1[sl].astype(np.float32)).unsqueeze(0)
        w2t = torch.from_numpy(cb2[sl].astype(np.float32)).unsqueeze(0)
        gtt = torch.from_numpy(gt[sl].astype(np.float32)).unsqueeze(0)
        mkt = torch.from_numpy(mk[sl].astype(np.float32)).unsqueeze(0)
        lmkt = torch.from_numpy(lmk[sl].astype(np.float32)).unsqueeze(0)
        segt = torch.from_numpy(seg[sl].astype(np.int64)).unsqueeze(0)

        if random.random() < 0.5:
            vt, w1t, w2t, gtt, mkt, lmkt, segt = [t.flip(-1) for t in (vt, w1t, w2t, gtt, mkt, lmkt, segt)]
        if random.random() < 0.20:
            pick = random.randrange(vt.shape[0])
            vt[pick] = torch.clamp(vt[pick] + torch.randn_like(vt[pick]) * noise, 0.0, 1.0) * mkt[0]

        vs.append(vt); w1s.append(w1t); w2s.append(w2t); gts.append(gtt)
        mks.append(mkt); lmks.append(lmkt); segs.append(segt)
        regs.append(torch.from_numpy(c["region_oh"].copy()))
    return tuple(torch.stack(xs, dim=0) for xs in (vs, w1s, w2s, gts, mks, lmks, segs, regs))


@torch.no_grad()
def predict_refiner(
    nets: list[nn.Module],
    case: dict[str, Any],
    device: torch.device,
    pz: int = 32,
    pxy: int = 160,
    sz: int = 16,
    sxy: int = 80,
    tile_batch: int = 6,
    tta: bool = True,
) -> np.ndarray:
    mk_np = case["mk_np"]
    D, H, W = mk_np.shape
    cb1, (ptd, pth, ptw) = _pad_3d_min(case["cb_w1"].astype(np.float32), pz, pxy, pxy, 0.0)
    cb2, _ = _pad_3d_min(case["cb_w2"].astype(np.float32), pz, pxy, pxy, 0.0)
    mk, _ = _pad_3d_min(case["mk01"].astype(np.float32), pz, pxy, pxy, 0.0)
    V = case["views"].shape[0]
    views_pad = np.stack([_pad_3d_min(case["views"][j].astype(np.float32), pz, pxy, pxy, 0.0)[0] for j in range(V)], axis=0)
    Dp, Hp, Wp = mk.shape

    zs, ys, xs = _tile_starts(Dp, pz, sz), _tile_starts(Hp, pxy, sxy), _tile_starts(Wp, pxy, sxy)
    win = _make_3d_blend_window(pz, pxy, pxy)
    pred_acc = np.zeros((Dp, Hp, Wp), dtype=np.float32)
    weight_acc = np.zeros((Dp, Hp, Wp), dtype=np.float32)
    reg_base = torch.from_numpy(case["region_oh"]).float().to(device).unsqueeze(0)

    b_v, b_w1, b_w2, b_mk, coords = [], [], [], [], []

    def _flush():
        if not b_v:
            return
        vt = torch.stack(b_v, dim=0).to(device, non_blocking=True)
        w1t = torch.stack(b_w1, dim=0).to(device, non_blocking=True)
        w2t = torch.stack(b_w2, dim=0).to(device, non_blocking=True)
        mkt = torch.stack(b_mk, dim=0).to(device, non_blocking=True)
        rt = reg_base.expand(vt.shape[0], -1)
        p_sum = torch.zeros((vt.shape[0], 1, pz, pxy, pxy), device=device, dtype=torch.float32)
        for net in nets:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p = net(vt, w1t, w2t, mkt, rt).float()
                if tta:
                    pf = net(vt.flip(-1), w1t.flip(-1), w2t.flip(-1), mkt.flip(-1), rt).float()
                    p = 0.5 * (p + pf.flip(-1))
            p_sum += p
        p_np = (p_sum / float(len(nets))).squeeze(1).cpu().numpy()
        for out_p, (z0, y0, x0) in zip(p_np, coords):
            pred_acc[z0:z0+pz, y0:y0+pxy, x0:x0+pxy] += out_p * win
            weight_acc[z0:z0+pz, y0:y0+pxy, x0:x0+pxy] += win
        b_v.clear(); b_w1.clear(); b_w2.clear(); b_mk.clear(); coords.clear()

    for z0 in zs:
        for y0 in ys:
            for x0 in xs:
                sl = (slice(z0, z0+pz), slice(y0, y0+pxy), slice(x0, x0+pxy))
                if not np.any(mk[sl] > 0.5):
                    continue
                b_v.append(torch.from_numpy(views_pad[(slice(None),) + sl]))
                b_w1.append(torch.from_numpy(cb1[sl]).unsqueeze(0))
                b_w2.append(torch.from_numpy(cb2[sl]).unsqueeze(0))
                b_mk.append(torch.from_numpy(mk[sl]).unsqueeze(0))
                coords.append((z0, y0, x0))
                if len(b_v) >= tile_batch:
                    _flush()
    _flush()
    out01 = (pred_acc / np.maximum(weight_acc, 1e-6))[ptd:ptd+D, pth:pth+H, ptw:ptw+W]
    return np.where(mk_np > 0.5, out01 * HU_RANGE + HU_MIN, HU_MIN).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view_dirs", nargs="+", required=True, help="List of model pred root dirs (containing val_preds/ & test_preds/)")
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--teacher3d_ckpt", default="", help="Optional frozen AnatPerceptNet3D best.pt")
    ap.add_argument("--teacher25d_ckpt", default="", help="Optional frozen AnatPerceptNet25D best.pt (applied slice-wise on Z-triplets)")
    ap.add_argument("--split_file", default="splits/seed42_2025_ALL.json")
    ap.add_argument("--native_dir", default="data_hr/native_elx_org")
    ap.add_argument("--ts_dir", default="exp_v9_rank6/ts_masks")
    ap.add_argument("--train_subset", default="val", choices=["val", "val_test"])
    ap.add_argument("--steps_per_fold", type=int, default=1800)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--anat_feat_w", type=float, default=0.12)
    ap.add_argument("--anat_logit_w", type=float, default=0.08)
    ap.add_argument("--oar_bnd_w", type=float, default=0.25)
    ap.add_argument("--oar_mean_w", type=float, default=0.15)
    ap.add_argument("--mse_w", type=float, default=0.0, help="Optional PSNR-aware masked MSE weight (e.g., 4.0)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run_test", type=int, default=1)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    native_dir, ts_dir = ROOT / a.native_dir, ROOT / a.ts_dir
    view_dirs = [ROOT / p for p in a.view_dirs]
    split = json.loads((ROOT / a.split_file).read_text(encoding="utf-8"))
    ckpt_dir = ROOT / a.ckpt_dir
    (ckpt_dir / "oof_preds").mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "test_preds").mkdir(parents=True, exist_ok=True)

    teacher_loss = None
    teacher25_loss = None
    if a.teacher25d_ckpt and (ROOT / a.teacher25d_ckpt).is_file():
        ck25 = torch.load(ROOT / a.teacher25d_ckpt, map_location=dev, weights_only=False)
        tnet25 = AnatPerceptNet25D(num_classes=int(ck25.get("num_classes", NUM_CLASSES)), in_slices=3, pretrained=False).to(dev)
        tnet25.load_state_dict(ck25["model_state_dict"])
        teacher25_loss = AnatPerceptLossWrapper(tnet25, temp=2.0).to(dev)
        print(f"[Refiner] Loaded frozen AnatPerceptNet25D (slice-wise) from {a.teacher25d_ckpt} (val_dice={ck25.get('val_dice', 0):.4f})", flush=True)
    elif a.teacher3d_ckpt and (ROOT / a.teacher3d_ckpt).is_file():
        ck = torch.load(ROOT / a.teacher3d_ckpt, map_location=dev, weights_only=False)
        tnet = AnatPerceptNet3D(num_classes=int(ck.get("num_classes", NUM_CLASSES)), base=20).to(dev)
        tnet.load_state_dict(ck["model_state_dict"])
        teacher_loss = AnatPerceptLossWrapper(tnet, temp=2.0).to(dev)
        print(f"[Refiner] Loaded frozen AnatPerceptNet3D from {a.teacher3d_ckpt} (val_dice={ck.get('val_dice', 0):.4f})", flush=True)

    tr_map: dict[str, dict[str, Any]] = {}
    for s in split["val"]:
        tr_map[s] = _load_bundle(native_dir, ts_dir, view_dirs, "val_preds", s)
    if a.train_subset == "val_test":
        for s in split["test"]:
            tr_map[s] = _load_bundle(native_dir, ts_dir, view_dirs, "test_preds", s)

    all_subjs = sorted(tr_map.keys())
    n_views = len(view_dirs)

    # Compute optimal simplex static prior (global & per-anatomy)
    g_all, v_all = [], []
    g_ba, v_ba = {k: [] for k in ANAT_ORDER}, {k: [] for k in ANAT_ORDER}
    for s in all_subjs:
        c = tr_map[s]
        b = c["mk_np"] > 0.5
        gt_b = c["gt_hu"][b]
        vs_b = [(c["views"][j].astype(np.float32) * HU_RANGE + HU_MIN)[b] for j in range(n_views)]
        g_all.append(gt_b); v_all.append(vs_b)
        g_ba[c["anat"]].append(gt_b); v_ba[c["anat"]].append(vs_b)
    w_init = _optimize_simplex_weights(g_all, v_all)
    w_by_anat = {an: _optimize_simplex_weights(g_ba[an], v_ba[an]) if g_ba[an] else w_init for an in ANAT_ORDER}
    print(f"[Static Init {n_views}-view] global={[round(x,3) for x in w_init]}", flush=True)
    for an in ANAT_ORDER:
        print(f"  [{an}] {[round(x,3) for x in w_by_anat[an]]}", flush=True)

    folds = _stratified_5folds(all_subjs)
    oof_t_accum = init_tissue_accum()
    oof_rows = []
    nets = []

    for f_idx in range(5):
        val_s = folds[f_idx]
        tr_c = [tr_map[s] for k in range(5) if k != f_idx for s in folds[k]]
        net = AnatGate3DRefiner(n_views=n_views, w_init=w_init, w_init_by_anat=w_by_anat).to(dev)
        if f_idx == 0:
            print(f"[AnatGate3DRefiner] params={sum(p.numel() for p in net.parameters()):,} views={n_views} subset={a.train_subset}", flush=True)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps_per_fold, eta_min=1e-5)

        best_mae = float("inf")
        best_sd = None
        t0 = time.time()
        for step in range(1, a.steps_per_fold + 1):
            net.train()
            vt, w1t, w2t, gtt, mkt, lmkt, segt, rt = [t.to(dev, non_blocking=True) for t in _sample_batch(tr_c, a.batch_size)]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                pred = net(vt, w1t, w2t, mkt, rt).float()
                l1 = masked_l1(pred, gtt, lmkt)
                bm = lmkt * (gtt >= BONE_01_THRESH).float()
                l_bone = masked_l1(pred, gtt, bm) if bm.sum() >= 32.0 else l1.new_zeros(())
                l_g3d, l_zg = _grad3d_and_zgrad(pred, gtt, lmkt)

                ps = soft_window_01(pred)
                gs = soft_window_01(gtt)
                l_soft = masked_l1(ps, gs, lmkt)
                l_sg3d = _grad3d_and_zgrad(ps, gs, lmkt)[0]

                b_sz, _, pz_sz, ph_sz, pw_sz = pred.shape
                l_ssim = 0.5 * ssim_loss(
                    pred.permute(0, 2, 1, 3, 4).reshape(b_sz * pz_sz, 1, ph_sz, pw_sz) * lmkt.permute(0, 2, 1, 3, 4).reshape(b_sz * pz_sz, 1, ph_sz, pw_sz),
                    gtt.permute(0, 2, 1, 3, 4).reshape(b_sz * pz_sz, 1, ph_sz, pw_sz) * lmkt.permute(0, 2, 1, 3, 4).reshape(b_sz * pz_sz, 1, ph_sz, pw_sz),
                    lmkt.permute(0, 2, 1, 3, 4).reshape(b_sz * pz_sz, 1, ph_sz, pw_sz),
                ) + 0.5 * ssim_loss(
                    ps.permute(0, 2, 1, 3, 4).reshape(b_sz * pz_sz, 1, ph_sz, pw_sz) * lmkt.permute(0, 2, 1, 3, 4).reshape(b_sz * pz_sz, 1, ph_sz, pw_sz),
                    gs.permute(0, 2, 1, 3, 4).reshape(b_sz * pz_sz, 1, ph_sz, pw_sz) * lmkt.permute(0, 2, 1, 3, 4).reshape(b_sz * pz_sz, 1, ph_sz, pw_sz),
                    lmkt.permute(0, 2, 1, 3, 4).reshape(b_sz * pz_sz, 1, ph_sz, pw_sz),
                )

                l_oar_b = oar_boundary_l1_loss(pred, gtt, segt, lmkt, is_3d=True) if a.oar_bnd_w > 0 else l1.new_zeros(())
                l_oar_m = oar_mean_hu_loss(pred, gtt, segt, lmkt) if a.oar_mean_w > 0 else l1.new_zeros(())
                l_mse = ((((pred - gtt) ** 2) * lmkt).sum() / lmkt.sum().clamp(min=1.0)) if a.mse_w > 0 else l1.new_zeros(())
                if teacher25_loss is not None and (a.anat_feat_w > 0 or a.anat_logit_w > 0):
                    # Sample 4 interior Z-triplets evenly spaced with jitter for strong 2.5D anatomical supervision
                    base_zs = (4, 12, 20, min(pz_sz - 2, 27))
                    zs = [max(1, min(pz_sz - 2, z + random.randint(-2, 2))) for z in base_zs]
                    p3 = torch.cat([pred[:, 0, z - 1 : z + 2] for z in zs], dim=0)
                    g3 = torch.cat([gtt[:, 0, z - 1 : z + 2] for z in zs], dim=0)
                    m3 = torch.cat([lmkt[:, 0, z - 1 : z + 2] for z in zs], dim=0)
                    l_af, l_al = teacher25_loss(p3, g3, m3, logit_weight=a.anat_logit_w)
                elif teacher_loss is not None and (a.anat_feat_w > 0 or a.anat_logit_w > 0):
                    l_af, l_al = teacher_loss(pred, gtt, lmkt, logit_weight=a.anat_logit_w)
                else:
                    l_af = l_al = l1.new_zeros(())

                loss = (
                    l1 + 0.45 * l_bone + 0.15 * l_g3d + 0.15 * l_zg
                    + 0.30 * l_soft + 0.15 * l_sg3d + 0.08 * l_ssim
                    + a.oar_bnd_w * l_oar_b + a.oar_mean_w * l_oar_m
                    + a.mse_w * l_mse
                    + a.anat_feat_w * l_af + a.anat_logit_w * l_al
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()

            if step % 300 == 0 or step == a.steps_per_fold:
                net.eval()
                maes = []
                for vs in val_s:
                    c = tr_map[vs]
                    pr = predict_refiner([net], c, dev, tta=True)
                    maes.append(float(np.abs(pr[c["mk_np"] > 0.5] - c["gt_hu"][c["mk_np"] > 0.5]).mean()))
                f_mae = float(np.mean(maes))
                if f_mae < best_mae:
                    best_mae = f_mae
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                print(f"  [Fold {f_idx} step {step}/{a.steps_per_fold}] oof_mae={f_mae:.3f} (best={best_mae:.3f}) ({time.time()-t0:.1f}s)", flush=True)

        assert best_sd is not None
        net.load_state_dict(best_sd)
        net.eval()
        _save_latest(ckpt_dir / f"fold{f_idx}_best.pt", {
            "model_state_dict": best_sd, "n_views": n_views, "w_init": w_init, "w_init_by_anat": w_by_anat,
            "best_oof_mae": best_mae, "val_subjects": val_s, "view_dirs": [str(p) for p in a.view_dirs],
        })
        nets.append(net)

        for vs in val_s:
            c = tr_map[vs]
            pr = predict_refiner([net], c, dev, tta=True)
            np.save(ckpt_dir / "oof_preds" / f"{vs}.npy", pr.astype(np.float32))
            oof_rows.append(score_native_case(c["gt_hu"], pr, c["mk_np"], vs, c["anat"], 0.0, oof_t_accum, compute_msssim=True))

    oof_sum = summarize_native_results("oof", oof_rows, oof_t_accum)
    ov = oof_sum["overall"]
    print(f"[OOF DONE] MAE={ov['mae_hu']['mean']:.3f}±{ov['mae_hu']['std']:.2f} PSNR={ov['psnr_body']['mean']:.3f} MS-SSIM={ov['ms_ssim']['mean']:.4f} Zgrad={ov['z_grad_mae_hu']['mean']:.2f} Bone={oof_sum['by_tissue']['bone']['mae']:.2f}", flush=True)

    out_data = {"oof": oof_sum, "w_init": w_init, "w_by_anat": w_by_anat, "args": vars(a)}
    if a.run_test and a.train_subset == "val":
        te_accum = init_tissue_accum()
        te_rows = []
        for s in sorted(split["test"]):
            c = _load_bundle(native_dir, ts_dir, view_dirs, "test_preds", s)
            pr = predict_refiner(nets, c, dev, tta=True)
            np.save(ckpt_dir / "test_preds" / f"{s}.npy", pr.astype(np.float32))
            te_rows.append(score_native_case(c["gt_hu"], pr, c["mk_np"], s, c["anat"], 0.0, te_accum, compute_msssim=True))
        te_sum = summarize_native_results("test", te_rows, te_accum)
        tov = te_sum["overall"]
        print(f"[TEST DONE] MAE={tov['mae_hu']['mean']:.3f}±{tov['mae_hu']['std']:.2f} PSNR={tov['psnr_body']['mean']:.3f} MS-SSIM={tov['ms_ssim']['mean']:.4f} Zgrad={tov['z_grad_mae_hu']['mean']:.2f} Bone={te_sum['by_tissue']['bone']['mae']:.2f}", flush=True)
        out_data["test"] = te_sum

    out_p = ROOT / a.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
