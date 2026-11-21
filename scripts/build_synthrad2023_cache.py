# -*- coding: utf-8 -*-
"""把 SynthRAD2023 Task2（brain / pelvis，.nii.gz）转成训练缓存格式。

产出：<cache_out>/train/n5/<anatomy>/<sid>.npy   [cbct, ct, mask]  256×256，float32
之后可直接用 scripts/register_elastix.py 配准。
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

SRC = pathlib.Path(r"D:\0_docs\huhengzhang\code\dataset\Task2")


def to256(vol: np.ndarray, size: int, mode: str) -> np.ndarray:
    """(D,H,W) -> (D,size,size)，逐层双线性/最近邻。"""
    t = torch.from_numpy(vol[:, None].astype(np.float32))      # (D,1,H,W)
    if mode == "nearest":
        y = F.interpolate(t, size=(size, size), mode=mode)
    else:
        y = F.interpolate(t, size=(size, size), mode=mode, align_corners=False)
    return y[:, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--anatomies", default="brain,pelvis")
    a = ap.parse_args()

    total = 0
    for anat in a.anatomies.split(","):
        src = SRC / anat
        dst = pathlib.Path(a.cache_out) / "train" / "n5" / anat.upper()
        dst.mkdir(parents=True, exist_ok=True)
        cases = sorted(p for p in src.iterdir()
                       if p.is_dir() and (p / "cbct.nii.gz").exists()
                       and (p / "ct.nii.gz").exists() and (p / "mask.nii.gz").exists())
        print(f"[{anat}] {len(cases)} 例 -> {dst}")
        for i, c in enumerate(cases, 1):
            out = dst / f"{c.name}.npy"
            if out.exists():
                continue
            im = sitk.ReadImage(str(c / "cbct.nii.gz"))
            cb = sitk.GetArrayFromImage(im).astype(np.float32)
            ct = sitk.GetArrayFromImage(sitk.ReadImage(str(c / "ct.nii.gz"))).astype(np.float32)
            mk = sitk.GetArrayFromImage(sitk.ReadImage(str(c / "mask.nii.gz"))).astype(np.float32)
            mk = (mk > 0.5).astype(np.float32)
            if cb.shape != ct.shape:
                # 只保留共同层数
                d = min(cb.shape[0], ct.shape[0])
                cb, ct, mk = cb[:d], ct[:d], mk[:d]
            cb256 = to256(cb, a.size, "bilinear")
            ct256 = to256(ct, a.size, "bilinear")
            mk256 = (to256(mk, a.size, "nearest") > 0.5).astype(np.float32)
            np.save(out, np.stack([cb256, ct256, mk256]).astype(np.float32))
            total += 1
            if i % 50 == 0:
                print(f"  {anat}: {i}/{len(cases)}", flush=True)
        print(f"[{anat}] done", flush=True)
    print("total", total)


if __name__ == "__main__":
    main()
