#!/usr/bin/env python3
"""prepare_real_cache.py — Pre-resize full SynthRAD volumes to spatial_size and
cache as .pt per subject, so training epochs only read small cached tensors
instead of decompressing full .nii.gz volumes every epoch.

Output layout (mirrors source anatomy dirs):
    {cache_dir}/train/n{n}/{BRAIN,PELVIS}/{subj}.pt
        each .pt is a dict {"cbct": (D,H,W), "ct": (D,H,W), "mask": (D,H,W)}

Usage:
    python scripts/prepare_real_cache.py \
        --src D:/0_docs/huhengzhang/code/dataset/Task2 \
        --cache data/real_cache \
        --n_slices 5 --spatial_size 128 --num_workers 4
"""
from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

ANATOMIES = ("brain", "pelvis")
OUT_ANATOMY = {"brain": "BRAIN", "pelvis": "PELVIS"}
MODALITIES = ("cbct", "ct", "mask")


def resize_volume(arr: np.ndarray, spatial_size: int) -> np.ndarray:
    """arr: (D, H, W) -> (D, S, S) via bilinear (nearest for mask handled by caller)."""
    t = torch.from_numpy(arr).float()
    if t.ndim == 2:
        t = t.unsqueeze(0)
    t = t.unsqueeze(0)  # (1, D, H, W)
    t = F.interpolate(t, size=(spatial_size, spatial_size), mode="bilinear", align_corners=False)
    return t.squeeze(0).squeeze(0).numpy()  # (D, S, S)


def process_subject(subj_dir: pathlib.Path, out_file: pathlib.Path,
                    spatial_size: int, overwrite: bool, only_center: bool = False,
                    n_windows: int = 1) -> bool:
    if out_file.exists() and not overwrite:
        return False
    data = {}
    for m in MODALITIES:
        src = subj_dir / f"{m}.nii.gz"
        if not src.exists():
            return False
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(src))).astype(np.float32)
        # Resize mask with nearest; ct/cbct with bilinear
        mode = "nearest" if m == "mask" else "bilinear"
        t = torch.from_numpy(arr).float()
        if t.ndim == 2:
            t = t.unsqueeze(0)
        t = t.unsqueeze(0)
        t = F.interpolate(t, size=(spatial_size, spatial_size), mode=mode,
                          align_corners=None if m == "mask" else False)
        t = t.squeeze(0).squeeze(0)  # (D, S, S)
        data[m] = t
    D = data["ct"].shape[0]
    if only_center:
        mid = D // 2
        # 强制 .clone() 以避免 torch.save 写入共享底层存储(否则文件仍巨大)
        data = {k: v[mid - 2:mid + 3].clone() for k, v in data.items()}  # 中心5层
    elif n_windows > 1:
        # ~均匀散布 n_windows 个窗口中心, 覆盖整个深度轴, 让模型见过各深度
        # (避免中心窗训练导致完整3D评估泛化差)
        half = 2  # 5层窗口的半宽
        centers = np.linspace(half, max(half, D - 1 - half), n_windows).astype(int)
        out = {}
        for m in ("cbct", "ct", "mask"):
            vol = data[m]
            ws = []
            for c in centers:
                lo = max(0, c - half)
                hi = min(D, c + half + 1)
                w = vol[lo:hi]
                pad = 5 - w.shape[0]
                if pad > 0:
                    w = F.pad(w, (0, 0, 0, 0, pad // 2, pad - pad // 2))
                ws.append(w)
            out[m] = torch.stack(ws).clone()  # (n_windows, 5, S, S)
        data = out
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, str(out_file))
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=str, required=True)
    p.add_argument("--cache", type=str, default="data/real_cache")
    p.add_argument("--n_slices", type=int, nargs="+", default=[5])
    p.add_argument("--spatial_size", type=int, default=128)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--center_window", action="store_true",
                   help="Store only the center n_slices window (much smaller files, faster load).")
    p.add_argument("--n_windows", type=int, default=1,
                   help=">1 stores n_windows evenly-spread 5-slice windows per subject "
                        "(covers full depth; avoids center-only training hurting 3D eval).")
    p.add_argument("--num_workers", type=int, default=1)
    args = p.parse_args()

    src = pathlib.Path(args.src)
    cache = pathlib.Path(args.cache)

    for n in args.n_slices:
        for anat in ANATOMIES:
            src_anat = src / anat
            if not src_anat.is_dir():
                continue
            subjects = sorted(d for d in src_anat.iterdir() if d.is_dir())
            t0 = time.time()
            done = 0
            for subj in subjects:
                out = cache / "train" / f"n{n}" / OUT_ANATOMY[anat] / f"{subj.name}.pt"
                if process_subject(subj, out, args.spatial_size, args.overwrite,
                                   only_center=args.center_window,
                                   n_windows=args.n_windows):
                    done += 1
            print(f"[{anat}] n{n}: {done}/{len(subjects)} cached in {time.time()-t0:.1f}s")

    # report
    for n in args.n_slices:
        for anat in ANATOMIES:
            d = cache / "train" / f"n{n}" / OUT_ANATOMY[anat]
            if d.is_dir():
                print(f"[n{n} {OUT_ANATOMY[anat]}] cached: {len(list(d.glob('*.pt')))}")
    print(f"cache root: {cache}")


if __name__ == "__main__":
    main()