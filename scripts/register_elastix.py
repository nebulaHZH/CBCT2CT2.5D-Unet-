#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""register_elastix.py — 用 Elastix（互信息）把 CT 配准到 CBCT，产出训练缓存。

为什么换掉 ANTs SyN
-------------------
SynthRAD2025 的组织者用 Elastix + 互信息把参考 CT 形变到 CBCT 上作为评分基准。
Boussot 等（arXiv:2609.29387）证明：体素指标强烈依赖"训练目标用的配准"与
"评测用的配准"是否一致 —— 模型会学到配准的几何约定，两套约定不匹配时指标系统性变差，
单是配准一项就能造成与榜首同量级的误差。我们此前用 ANTs SyN，与官方 Elastix 约定不同。

用法
----
    python scripts/register_elastix.py --cache_in .../cache256 --cache_out .../cache256_elx \
        --anatomy AB --stages rigid,affine,bspline
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import pathlib
import time

import numpy as np

ITK_THREADS = 4


def register_one(args):
    src, dst, stages = args
    import itk

    itk.set_nthreads(ITK_THREADS)
    a = np.load(src)
    cbct = a[0].astype(np.float32)
    ct = a[1].astype(np.float32)
    mask = a[2].astype(np.float32)

    fixed = itk.image_from_array(cbct)
    moving = itk.image_from_array(ct)
    moving_m = itk.image_from_array(mask)

    po = itk.ParameterObject.New()
    for s in stages:
        pm = po.GetDefaultParameterMap(s)
        pm["Metric"] = ["AdvancedMattesMutualInformation"]
        if s == "bspline":
            pm["FinalGridSpacingInPhysicalUnits"] = ["20"]
        po.AddParameterMap(pm)

    t0 = time.time()
    res = itk.elastix_registration_method(
        fixed, moving, parameter_object=po,
        log_to_console=False, output_directory="",
    )
    warped = np.asarray(itk.array_from_image(res[0]))

    wm = np.asarray(itk.array_from_image(
        itk.transformix_filter(moving_m, res[1], log_to_console=False)))
    wmask = (wm > 0.5).astype(np.float32)

    np.save(dst, np.stack([cbct, warped.astype(np.float32), wmask]))
    return str(src), round(time.time() - t0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_in", required=True)
    ap.add_argument("--cache_out", required=True)
    ap.add_argument("--anatomy", default="")
    ap.add_argument("--stages", default="rigid,affine,bspline")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    src_root = pathlib.Path(a.cache_in) / "train" / "n5"
    dst_root = pathlib.Path(a.cache_out) / "train" / "n5"
    files = sorted(src_root.rglob("*.npy"))
    if a.anatomy:
        files = [f for f in files if f.parent.name == a.anatomy]
    print(f"[elx] {len(files)} cases, stages={a.stages}, workers={a.workers}", flush=True)

    stages = a.stages.split(",")
    jobs = []
    for f in files:
        out = dst_root / f.relative_to(src_root)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            continue
        jobs.append((str(f), str(out), stages))

    print(f"[elx] pending {len(jobs)}", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        for i, (src, sec) in enumerate(pool.imap_unordered(register_one, jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                el = time.time() - t0
                eta = el / i * (len(jobs) - i) / 60
                print(f"  [{i}/{len(jobs)}] {pathlib.Path(src).stem} {sec}s  "
                      f"elapsed {el/60:.0f} min, eta {eta:.0f} min", flush=True)


if __name__ == "__main__":
    main()
