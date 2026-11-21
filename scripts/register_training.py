#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""register_training.py — 用 ANTs SyN 把训练集的 CT 形变配准到 CBCT，并重建缓存。

官方对 val/test 的 GT 做过形变配准，训练集没有；这会让模型学到"平均解剖"。
本脚本对训练对做同样的配准，产出与 cache256 同结构的 cache_reg：只把 CT 通道
换成配准后的 CT，CBCT / mask 通道原样沿用。

用法：
    python scripts/register_training.py --cache_in <cache256> --cache_out <cache256_reg> ^
      --anatomy AB --workers 2 --limit 0
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import ants
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

SRC = pathlib.Path(r"D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2\extracted\synthRAD2025_Task2_Train\Task2")
SIZE = 256


def resize_to(arr: np.ndarray, size: int) -> np.ndarray:
    t = torch.from_numpy(arr).float().unsqueeze(1)
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t.squeeze(1).numpy()


def register_one(anat: str, subj: str, cache_in: pathlib.Path, cache_out: pathlib.Path,
                 downsample: float) -> str:
    out = cache_out / "train" / "n5" / anat / f"{subj}.npy"
    if out.exists():
        return "skip"
    src = cache_in / "train" / "n5" / anat / f"{subj}.npy"
    if not src.exists():
        return "no-cache"
    fcb = SRC / anat / subj / "cbct.mha"
    fct = SRC / anat / subj / "ct.mha"
    if not (fcb.exists() and fct.exists()):
        return "no-mha"

    fixed = ants.image_read(str(fcb))
    moving = ants.image_read(str(fct))

    if downsample and downsample > 1:
        fxd_s = ants.resample_image(fixed, (downsample,) * 3, use_voxels=False, interp_type=0)
        mov_s = ants.resample_image(moving, (downsample,) * 3, use_voxels=False, interp_type=1)
    else:
        fxd_s, mov_s = fixed, moving

    reg = ants.registration(fixed=fxd_s, moving=mov_s, type_of_transform="SyN",
                            aff_metric="mattes", syn_metric="mattes",
                            aff_iterations=(2100, 1200, 200, 0),
                            reg_iterations=(100, 70, 50, 20),
                            flow_sigma=3, total_sigma=0, grad_step=0.2, verbose=False)
    warped = ants.apply_transforms(fixed=fixed, moving=moving,
                                   transformlist=reg["fwdtransforms"],
                                   interpolator="linear")
    ct_w = warped.numpy().transpose(2, 1, 0).astype(np.float32)     # (z,y,x) HU

    raw = np.load(src, mmap_mode="r")
    cb_ch = np.array(raw[0]); mk_ch = np.array(raw[2])
    ct256 = resize_to(ct_w, SIZE)

    D = min(cb_ch.shape[0], ct256.shape[0])
    arr = np.stack([cb_ch[:D], ct256[:D], mk_ch[:D]], axis=0).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_in", required=True)
    ap.add_argument("--cache_out", required=True)
    ap.add_argument("--anatomy", nargs="+", default=["AB"])
    ap.add_argument("--downsample", type=float, default=2.0,
                    help="配准前下采样到该 mm 各向同性（1.0=不下采样，慢 8 倍）")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    cin, cout = pathlib.Path(a.cache_in), pathlib.Path(a.cache_out)
    t0 = time.time()
    for anat in a.anatomy:
        subs = sorted(f.stem for f in (cin / "train" / "n5" / anat).glob("*.npy"))
        if a.limit:
            subs = subs[: a.limit]
        print(f"[{anat}] {len(subs)} subjects", flush=True)
        for i, s in enumerate(subs, 1):
            t = time.time()
            try:
                st = register_one(anat, s, cin, cout, a.downsample)
            except Exception as e:                     # noqa: BLE001
                print(f"  [{i}/{len(subs)}] {s} FAIL {type(e).__name__}: {e}", flush=True)
                continue
            if st == "ok" or i % 10 == 0:
                print(f"  [{i}/{len(subs)}] {s} {st} {time.time()-t:.0f}s "
                      f"(elapsed {(time.time()-t0)/3600:.1f}h)", flush=True)
    print(f"[done] {(time.time()-t0)/3600:.2f} h -> {cout}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
