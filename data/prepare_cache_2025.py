#!/usr/bin/env python3
"""prepare_cache_2025.py — 把 SynthRAD2025 Task2 训练集转成 memmap 缓存。

与 2023 版（data/prepare_memmap.py）的差异：
  * 源是 .mha 目录：{src}/synthRAD2025_Task2_Train/Task2/{HN,TH,AB}/<subj>/{cbct,ct,mask}.mha
  * **CBCT 已经是 HU 域并裁到 [-1024, 3071]**（2023 的 CBCT 是原始值，要逐体积 min-max）。
    因此这里对 cbct / ct **统一用固定窗 [-1024, 3071]** 归一化：
    把 cbct_range.json 里每例的 [lo, hi] 写成 [-1024, 3071]，
    这样 MmapVolDataset 的 (x-lo)/(hi-lo) 正好等于固定窗归一化，无需改数据集类。
  * 只重建中心层，输出 (3, D, S, S) float32，通道 0/1/2 = cbct / ct / mask

用法：
    python data/prepare_cache_2025.py ^
      --src D:/.../SynthRAD2025_Task2/extracted ^
      --dst D:/.../SynthRAD2025_Task2/cache256 ^
      --spatial_size 256
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

HU_MIN, HU_MAX = -1024.0, 3071.0


def read_volume(path: pathlib.Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)


def resize_vol(arr: np.ndarray, size: int, mode: str) -> np.ndarray:
    """(D,H,W) -> (D,size,size)。"""
    t = torch.from_numpy(arr)[:, None]          # (D,1,H,W)
    align = None if mode == "nearest" else False
    t = F.interpolate(t, size=(size, size), mode=mode, align_corners=align)
    return t[:, 0].numpy()


def convert_one(subj_dir: pathlib.Path, dst: pathlib.Path, size: int) -> tuple[int, bool]:
    if dst.exists():
        return 0, True
    paths = {m: subj_dir / f"{m}.mha" for m in ("cbct", "ct", "mask")}
    if not all(p.is_file() for p in paths.values()):
        return 0, False

    cb = np.clip(read_volume(paths["cbct"]), HU_MIN, HU_MAX)
    ct = np.clip(read_volume(paths["ct"]), HU_MIN, HU_MAX)
    mk = read_volume(paths["mask"])

    cb = resize_vol(cb, size, "bilinear")
    ct = resize_vol(ct, size, "bilinear")
    mk = (resize_vol(mk, size, "nearest") > 0.5).astype(np.float32)

    arr = np.stack([cb, ct, mk], axis=0).astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, arr)
    return arr.nbytes, True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="解压后的根（含 synthRAD2025_Task2_Train/Task2）")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--spatial_size", type=int, default=256)
    ap.add_argument("--anatomy", nargs="+", default=["HN", "TH", "AB"])
    a = ap.parse_args()

    src = pathlib.Path(a.src) / "synthRAD2025_Task2_Train" / "Task2"
    dst_root = pathlib.Path(a.dst) / "train" / "n5"
    ranges: dict[str, list[float]] = {}
    total_b, n_ok, n_skip = 0, 0, 0
    t0 = time.time()

    for anat in a.anatomy:
        d = src / anat
        subs = sorted([p for p in d.iterdir() if p.is_dir()])
        for i, s in enumerate(subs):
            nb, ok = convert_one(s, dst_root / anat / f"{s.name}.npy", a.spatial_size)
            if ok:
                n_ok += 1
                ranges[s.name] = [HU_MIN, HU_MAX]
                total_b += nb
            else:
                n_skip += 1
            if (i + 1) % 50 == 0:
                print(f"  [{anat}] {i+1}/{len(subs)}  {total_b/1e9:.1f} GB  "
                      f"{(time.time()-t0)/60:.1f} min", flush=True)
        print(f"[{anat}] {len(subs)} done", flush=True)

    (dst_root / "cbct_range.json").write_text(json.dumps(ranges), encoding="utf-8")
    print(f"[done] {n_ok} ok / {n_skip} skipped, {total_b/1e9:.1f} GB, "
          f"{(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
