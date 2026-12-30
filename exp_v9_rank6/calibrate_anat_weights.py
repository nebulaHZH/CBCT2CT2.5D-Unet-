#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""calibrate_anat_weights.py — Measure raw loss magnitudes of AnatPerceptLossWrapper
and OAR losses on real `v8_axial_val` predictions vs GT CTs so `--anat_feat_w`,
`--anat_logit_w`, `--oar_bnd_w`, and `--oar_mean_w` are tuned cleanly to target ~15-25%
of total loss magnitude (zero guesswork!).
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "exp_v9_rank6") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v9_rank6"))

import numpy as np
import torch

from anat_teacher import AnatPerceptNet25D, AnatPerceptNet3D, HU_MIN, HU_RANGE
from losses_v9 import AnatPerceptLossWrapper, oar_boundary_l1_loss, oar_mean_hu_loss
from organ_vocab import NUM_CLASSES, remap_to_compact
from scripts.eval_native_protocol import load_native_case


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.loads((ROOT / "splits" / "seed42_2025_ALL.json").read_text(encoding="utf-8"))
    subjs = sorted(split["val"])[:12]
    native_dir = ROOT / "data_hr" / "native_elx_org"
    ts_dir = ROOT / "exp_v9_rank6" / "ts_masks"
    pred_dir = ROOT / "checkpoints" / "HR_25D_Axial_DualWin" / "val_preds"

    t25_p = ROOT / "exp_v9_rank6" / "checkpoints" / "teacher_25d" / "best.pt"
    if t25_p.is_file():
        ck = torch.load(t25_p, map_location=dev, weights_only=False)
        t25 = AnatPerceptNet25D(num_classes=int(ck.get("num_classes", NUM_CLASSES)), in_slices=3, pretrained=False).to(dev)
        t25.load_state_dict(ck["model_state_dict"])
        lw25 = AnatPerceptLossWrapper(t25, temp=2.0).to(dev)
        vals = {"l1": [], "l_af": [], "l_al": [], "l_ob": [], "l_om": []}
        for s in subjs:
            an = s[1:3]
            _, gt_hu, mk_np = load_native_case(native_dir / "train" / an / f"{s}.npy")
            pr_hu = np.load(pred_dir / f"{s}.npy").astype(np.float32)
            seg = remap_to_compact(np.load(ts_dir / an / f"{s}.npz")["seg"])
            D = gt_hu.shape[0]
            zc = D // 2
            zs = [max(0, min(D - 1, z)) for z in (zc - 1, zc, zc + 1)]
            p3 = torch.from_numpy(np.clip((pr_hu[zs] - HU_MIN) / HU_RANGE, 0.0, 1.0)).unsqueeze(0).to(dev)
            g3 = torch.from_numpy(np.clip((gt_hu[zs] - HU_MIN) / HU_RANGE, 0.0, 1.0)).unsqueeze(0).to(dev)
            m3 = torch.from_numpy((mk_np[zs] > 0.5).astype(np.float32)).unsqueeze(0).to(dev)
            s1 = torch.from_numpy(seg[zc].astype(np.int64)).unsqueeze(0).unsqueeze(0).to(dev)
            l1 = ((p3 - g3).abs() * m3).sum() / m3.sum().clamp(min=1.0)
            lf, ll = lw25(p3, g3, m3, logit_weight=1.0)
            lb = oar_boundary_l1_loss(p3[:, 1:2], g3[:, 1:2], s1, m3[:, 1:2], is_3d=False)
            lm = oar_mean_hu_loss(p3[:, 1:2], g3[:, 1:2], s1, m3[:, 1:2])
            vals["l1"].append(float(l1.item()))
            vals["l_af"].append(float(lf.item()))
            vals["l_al"].append(float(ll.item()))
            vals["l_ob"].append(float(lb.item()))
            vals["l_om"].append(float(lm.item()))
        print("=== 2.5D Loss Calibration (mean on 12 real v8_axial_val slices) ===")
        for k, v in vals.items():
            print(f"  {k:6s}: {np.mean(v):.5f}")
        l1_m = np.mean(vals["l1"])
        # Target each term ~ 10-15% of raw l1 magnitude
        print("  Suggested weights (targeting ~10-15% of L1 each):")
        print(f"    --anat_feat_w  {min(0.25, 0.12 * l1_m / max(np.mean(vals['l_af']), 1e-6)):.4f}")
        print(f"    --anat_logit_w {min(0.25, 0.12 * l1_m / max(np.mean(vals['l_al']), 1e-6)):.4f}")
        print(f"    --oar_bnd_w    {min(1.00, 0.18 * l1_m / max(np.mean(vals['l_ob']), 1e-6)):.4f}")
        print(f"    --oar_mean_w   {min(1.00, 0.15 * l1_m / max(np.mean(vals['l_om']), 1e-6)):.4f}")

    t3_p = ROOT / "exp_v9_rank6" / "checkpoints" / "teacher_3d" / "best.pt"
    if t3_p.is_file():
        ck = torch.load(t3_p, map_location=dev, weights_only=False)
        t3 = AnatPerceptNet3D(num_classes=int(ck.get("num_classes", NUM_CLASSES)), base=20).to(dev)
        t3.load_state_dict(ck["model_state_dict"])
        lw3 = AnatPerceptLossWrapper(t3, temp=2.0).to(dev)
        b_dir = ROOT / "checkpoints" / "HR_3D_Blender_ACD" / "oof_preds"
        vals3 = {"l1": [], "l_af": [], "l_al": [], "l_ob": [], "l_om": []}
        for s in subjs[:6]:
            an = s[1:3]
            _, gt_hu, mk_np = load_native_case(native_dir / "train" / an / f"{s}.npy")
            pr_hu = np.load(b_dir / f"{s}.npy").astype(np.float32)
            seg = remap_to_compact(np.load(ts_dir / an / f"{s}.npz")["seg"])
            D, H, W = gt_hu.shape
            z0 = max(0, D // 2 - 16); y0 = max(0, H // 2 - 80); x0 = max(0, W // 2 - 80)
            sl = (slice(z0, min(D, z0 + 32)), slice(y0, min(H, y0 + 160)), slice(x0, min(W, x0 + 160)))
            pv = torch.from_numpy(np.clip((pr_hu[sl] - HU_MIN) / HU_RANGE, 0.0, 1.0)).unsqueeze(0).unsqueeze(0).to(dev)
            gv = torch.from_numpy(np.clip((gt_hu[sl] - HU_MIN) / HU_RANGE, 0.0, 1.0)).unsqueeze(0).unsqueeze(0).to(dev)
            mv = torch.from_numpy((mk_np[sl] > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(dev)
            sv = torch.from_numpy(seg[sl].astype(np.int64)).unsqueeze(0).unsqueeze(0).to(dev)
            l1 = ((pv - gv).abs() * mv).sum() / mv.sum().clamp(min=1.0)
            lf, ll = lw3(pv, gv, mv, logit_weight=1.0)
            lb = oar_boundary_l1_loss(pv, gv, sv, mv, is_3d=True)
            lm = oar_mean_hu_loss(pv, gv, sv, mv)
            vals3["l1"].append(float(l1.item()))
            vals3["l_af"].append(float(lf.item()))
            vals3["l_al"].append(float(ll.item()))
            vals3["l_ob"].append(float(lb.item()))
            vals3["l_om"].append(float(lm.item()))
        print("=== 3D Loss Calibration (mean on 6 real v8_blender_val crops) ===")
        for k, v in vals3.items():
            print(f"  {k:6s}: {np.mean(v):.5f}")
        l1_m = np.mean(vals3["l1"])
        print("  Suggested weights for AnatGate3DRefiner:")
        print(f"    --anat_feat_w  {min(0.25, 0.12 * l1_m / max(np.mean(vals3['l_af']), 1e-6)):.4f}")
        print(f"    --anat_logit_w {min(0.25, 0.12 * l1_m / max(np.mean(vals3['l_al']), 1e-6)):.4f}")
        print(f"    --oar_bnd_w    {min(1.00, 0.18 * l1_m / max(np.mean(vals3['l_ob']), 1e-6)):.4f}")
        print(f"    --oar_mean_w   {min(1.00, 0.15 * l1_m / max(np.mean(vals3['l_om']), 1e-6)):.4f}")


if __name__ == "__main__":
    main()
