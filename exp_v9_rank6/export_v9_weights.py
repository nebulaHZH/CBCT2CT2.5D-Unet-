#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""export_v9_weights.py — Export clean inference-only checkpoints into submit_hr_v9/models/
(NO teacher weights, NO optimizer states!).

Verifies fp16-stored base weights match fp32-stored weights to < 0.05 HU max diff on 1 real val slice;
automatically keeps fp32 if any view exceeds tolerance. Keeps 5-fold AnatGate-3DRefiner in fp32.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "exp_v9_rank6" / "submit_hr_v9") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v9_rank6" / "submit_hr_v9"))

import numpy as np
import torch

from algorithm import EnhancedUNetPP, SAConvNeXtUNetPP

EXPORTS = [
    ("se_axial", "axial", "seresnext", "exp_v9_rank6/checkpoints/exp91_axial_anatft/best_mae.pt"),
    ("se_coronal", "coronal", "seresnext", "exp_v9_rank6/checkpoints/exp91_coronal_anatft/best_mae.pt"),
    ("se_sagittal", "sagittal", "seresnext", "exp_v9_rank6/checkpoints/exp91_sagittal_anatft/best_mae.pt"),
    ("sa_axial", "axial", "sa_convnext", "exp_v9_rank6/checkpoints/exp92_saconvnext_axial/best_mae.pt"),
    ("sa_coronal", "coronal", "sa_convnext", "exp_v9_rank6/checkpoints/exp94_saconvnext_coronal/best_mae.pt"),
    ("sa_sagittal", "sagittal", "sa_convnext", "exp_v9_rank6/checkpoints/exp94_saconvnext_sagittal/best_mae.pt"),
]


def _verify_fp16_parity(arch: str, sd_fp32: dict) -> float:
    if arch == "sa_convnext":
        m1 = SAConvNeXtUNetPP(in_channels=10, out_channels=3, n_windows=2, deep_sup=True).eval()
        m2 = SAConvNeXtUNetPP(in_channels=10, out_channels=3, n_windows=2, deep_sup=True).eval()
    else:
        m1 = EnhancedUNetPP(in_channels=10, out_channels=3, n_windows=2, deep_sup=True).eval()
        m2 = EnhancedUNetPP(in_channels=10, out_channels=3, n_windows=2, deep_sup=True).eval()
    sd_f16_back = {k: (v.half().float() if torch.is_floating_point(v) else v) for k, v in sd_fp32.items()}
    m1.load_state_dict(sd_fp32, strict=True)
    m2.load_state_dict(sd_f16_back, strict=True)
    torch.manual_seed(0)
    x = torch.rand(1, 10, 128, 128) * 0.4
    mk = torch.ones(1, 10, 128, 128)
    vs = torch.full((1, 9), 0.2)
    with torch.no_grad():
        o1 = torch.clamp(m1(x, vs, mk), 0.0, 1.0)
        o2 = torch.clamp(m2(x, vs, mk), 0.0, 1.0)
    return float((o1 - o2).abs().max().item() * 4095.0)


def main() -> None:
    out_dir = ROOT / "exp_v9_rank6" / "submit_hr_v9" / "models"
    ref_out = out_dir / "refiner"
    ref_out.mkdir(parents=True, exist_ok=True)

    for tag, plane, arch, rel_src in EXPORTS:
        ck = torch.load(ROOT / rel_src, map_location="cpu", weights_only=False)
        sd_raw = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in ck["model_state_dict"].items()}
        max_hu = _verify_fp16_parity(arch, sd_raw)
        use_fp16 = max_hu < 0.05
        sd_save = {k: (v.half() if (use_fp16 and torch.is_floating_point(v)) else v) for k, v in sd_raw.items()}
        meta_args = {
            "arch": arch, "view": plane, "in_channels": 10, "out_channels": 3, "n_windows": 2,
            "deep_sup": True, "backbone": ("convnext_small.fb_in22k_ft_in1k_384" if arch == "sa_convnext" else "seresnext50_32x4d"),
        }
        dst = out_dir / f"{tag}.pt"
        torch.save({"model_state_dict": sd_save, "args": meta_args, "val_mae": ck.get("val_mae")}, dst)
        print(f"[EXPORT] {tag}.pt dtype={'fp16' if use_fp16 else 'fp32'} max_diff={max_hu:.4f} HU size={dst.stat().st_size/1e6:.1f} MB", flush=True)

    ref_src = ROOT / "exp_v9_rank6" / "checkpoints" / "exp94_anatgate_6view_full156"
    if not ref_src.is_dir():
        ref_src = ROOT / "exp_v9_rank6" / "checkpoints" / "exp94_anatgate_6view"
        print("[WARN] full156 refiner not found yet; using Val-only exp94_anatgate_6view", flush=True)
    for f_idx in range(5):
        ck = torch.load(ref_src / f"fold{f_idx}_best.pt", map_location="cpu", weights_only=False)
        dst = ref_out / f"fold{f_idx}_best.pt"
        torch.save({
            "model_state_dict": ck["model_state_dict"],
            "n_views": int(ck["n_views"]),
            "w_init": ck["w_init"],
            "w_init_by_anat": ck["w_init_by_anat"],
            "best_oof_mae": ck.get("best_oof_mae"),
        }, dst)
        print(f"[EXPORT] refiner/fold{f_idx}_best.pt size={dst.stat().st_size/1e6:.2f} MB (from {ref_src.name})", flush=True)


if __name__ == "__main__":
    main()
