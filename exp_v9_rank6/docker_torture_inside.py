#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""docker_torture_inside.py — Runs all 8/8 parity & torture tests inside the real Linux
Docker container (PyTorch 2.4.0+cu121, exact Grand Challenge runtime!).
"""
from __future__ import annotations

import pathlib
import sys
import time

sys.path.insert(0, "/opt/algorithm")

import numpy as np
import SimpleITK as sitk
import torch

from algorithm import HU_MAX, HU_MIN, Hetero6ViewSctPredictor


def _assert_valid(out: sitk.Image, ref: sitk.Image, label: str) -> np.ndarray:
    assert out.GetSize() == ref.GetSize(), f"[{label}] size mismatch: {out.GetSize()} vs {ref.GetSize()}"
    assert np.allclose(out.GetSpacing(), ref.GetSpacing(), atol=1e-3), f"[{label}] spacing mismatch"
    assert np.allclose(out.GetOrigin(), ref.GetOrigin(), atol=1e-2), f"[{label}] origin mismatch"
    assert np.allclose(out.GetDirection(), ref.GetDirection(), atol=1e-3), f"[{label}] direction mismatch"
    arr = sitk.GetArrayFromImage(out)
    assert np.all(np.isfinite(arr)), f"[{label}] non-finite output!"
    assert arr.min() >= HU_MIN - 1e-3 and arr.max() <= HU_MAX + 1e-3, f"[{label}] HU out of bounds"
    return arr


def main() -> None:
    md = pathlib.Path("/opt/algorithm/models")
    views = [
        ("se_axial", "axial", md / "se_axial.pt"),
        ("se_coronal", "coronal", md / "se_coronal.pt"),
        ("se_sagittal", "sagittal", md / "se_sagittal.pt"),
        ("sa_axial", "axial", md / "sa_axial.pt"),
        ("sa_coronal", "coronal", md / "sa_coronal.pt"),
        ("sa_sagittal", "sagittal", md / "sa_sagittal.pt"),
    ]
    refs = sorted((md / "refiner").glob("fold*_best.pt"))
    assert len(refs) == 5, f"Expected 5 refiner folds, got {len(refs)}"
    pred = Hetero6ViewSctPredictor(views, refs, slice_stride=2, keep_on_cpu=True)

    im = sitk.ReadImage("/e2e_in/images/cbct/2ABA041.mha")
    mk = sitk.ReadImage("/e2e_in/images/body/2ABA041.mha")
    cb_hu = sitk.GetArrayFromImage(im).astype(np.float32)
    mk_np = (sitk.GetArrayFromImage(mk) > 0).astype(np.uint8)

    # 1. Default AMP (torch.float16 on all CUDA GPUs: T4, A10G, L4, 4060 Ti)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out_def = pred.run(im, mk, "AB")
    dt_def = time.perf_counter() - t0
    vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    arr_def = _assert_valid(out_def, im, "real_default_fp16")
    print(f"[DOCKER PASS 1] default fp16 AMP latency={dt_def:.1f}s peak_vram={vram_gb:.2f}GB range=[{arr_def.min():.1f},{arr_def.max():.1f}]", flush=True)

    # 2. Strict FP32 parity check (fp16 AMP vs exact fp32)
    old_amp = pred.amp_dtype
    pred.amp_dtype = torch.float32
    t0 = time.perf_counter()
    out_f32 = pred.run(im, mk, "AB")
    dt_f32 = time.perf_counter() - t0
    pred.amp_dtype = old_amp
    arr_f32 = _assert_valid(out_f32, im, "ref_fp32")
    diff_f32 = float(np.abs(arr_def[mk_np > 0] - arr_f32[mk_np > 0]).mean())
    print(f"[DOCKER PASS 2] fp16 vs fp32 parity latency_fp32={dt_f32:.1f}s mean_diff={diff_f32:.3f}HU", flush=True)
    assert diff_f32 < 0.5, f"fp16 vs fp32 drift too large: {diff_f32:.3f}"

    # 3. Non-standard spacing 0.8x0.8x2.0
    sub_cb = cb_hu[:40, :200, :200].copy()
    sub_mk = mk_np[:40, :200, :200].copy()
    im_sp = sitk.GetImageFromArray(sub_cb); im_sp.SetSpacing((0.8, 0.8, 2.0))
    mk_sp = sitk.GetImageFromArray(sub_mk); mk_sp.SetSpacing((0.8, 0.8, 2.0))
    _assert_valid(pred.run(im_sp, mk_sp, "TH"), im_sp, "nonstd_spacing")
    print("[DOCKER PASS 3] Non-standard spacing (0.8, 0.8, 2.0)", flush=True)

    # 4. Tall-Z tiling (D=160)
    tz_cb = np.full((160, 192, 192), -1024.0, dtype=np.float32); tz_cb[40:120, 40:150, 40:150] = -100.0
    tz_mk = np.zeros((160, 192, 192), dtype=np.uint8); tz_mk[40:120, 40:150, 40:150] = 1
    im_tz = sitk.GetImageFromArray(tz_cb); im_tz.SetSpacing((1.0, 1.0, 3.0))
    mk_tz = sitk.GetImageFromArray(tz_mk); mk_tz.SetSpacing((1.0, 1.0, 3.0))
    _assert_valid(pred.run(im_tz, mk_tz, "AB"), im_tz, "tall_z_160")
    print("[DOCKER PASS 4] Tall-Z tiling (D=160)", flush=True)

    # 5. Poisoned NaN/Inf input
    nan_cb = sub_cb.copy(); nan_cb[5, 50, 50] = np.nan; nan_cb[6, 50, 50] = np.inf; nan_cb[7, 50, 50] = -np.inf
    im_nan = sitk.GetImageFromArray(nan_cb); im_nan.SetSpacing((1.0, 1.0, 3.0))
    mk_nan = sitk.GetImageFromArray(sub_mk); mk_nan.SetSpacing((1.0, 1.0, 3.0))
    _assert_valid(pred.run(im_nan, mk_nan, "HN"), im_nan, "nan_inf")
    print("[DOCKER PASS 5] NaN/Inf input sanitization", flush=True)

    # 6. Mismatched mask size/spacing/origin
    mk_mis = sitk.GetImageFromArray(sub_mk[:, ::2, ::2]); mk_mis.SetSpacing((2.0, 2.0, 3.0)); mk_mis.SetOrigin((1.0, -1.0, 0.0))
    _assert_valid(pred.run(im_nan, mk_mis, "AB"), im_nan, "mismatched_mask")
    print("[DOCKER PASS 6] Mismatched mask auto-alignment", flush=True)

    # 7. Empty mask -> exact HU_MIN
    mk_emp = sitk.GetImageFromArray(np.zeros_like(sub_mk)); mk_emp.SetSpacing((1.0, 1.0, 3.0))
    arr_emp = _assert_valid(pred.run(im_nan, mk_emp, "AB"), im_nan, "empty_mask")
    assert np.all(arr_emp == HU_MIN)
    print("[DOCKER PASS 7] Empty mask -> exact HU_MIN", flush=True)

    # 8. Unknown dict region fallback
    _assert_valid(pred.run(im_nan, mk_nan, {"region": "UNKNOWN_XYZ"}), im_nan, "unknown_region")
    print("[DOCKER PASS 8] Unknown/dict region fallback", flush=True)

    print("=== ALL 8/8 LINUX DOCKER TORTURE TESTS PASSED! ===", flush=True)


if __name__ == "__main__":
    main()
