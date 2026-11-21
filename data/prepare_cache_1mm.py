#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prepare_cache_1mm.py — 1 mm 面内分辨率的 memmap 缓存（中心裁剪，不缩放）。

与 prepare_cache_2025.py 的区别：**不做 resize**，保留 1×1×3 mm 的原始面内分辨率，
只做中心裁剪/补零到 size×size（默认 384）。这样骨小梁、气体、界面的细节不被抹掉。

用法：
    python data/prepare_cache_1mm.py --src D:/.../SynthRAD2025_Task2/extracted ^
      --dst D:/.../SynthRAD2025_Task2/cache1mm384 --size 384 --anatomy AB HN TH

输出：{dst}/train/n5/{anat}/{subj}.npy  (3, D, size, size) float32，通道 0/1/2 = cbct/ct/mask
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import SimpleITK as sitk

HU_MIN, HU_MAX = -1024.0, 3071.0


def read_volume(path: pathlib.Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)


def center_crop_pad(arr: np.ndarray, size: int) -> np.ndarray:
    """(D,H,W) -> (D,size,size)，中心裁剪或边缘补零。"""
    D, H, W = arr.shape
    out = np.full((D, size, size), HU_MIN, dtype=np.float32)
    h0 = (H - size) // 2 if H >= size else 0
    w0 = (W - size) // 2 if W >= size else 0
    sh = min(H, size); sw = min(W, size)
    dh = (size - sh) // 2
    dw = (size - sw) // 2
    out[:, dh:dh + sh, dw:dw + sw] = arr[:, h0:h0 + sh, w0:w0 + sw]
    return out


def convert_one(subj_dir: pathlib.Path, dst: pathlib.Path, size: int) -> tuple[int, bool]:
    if dst.exists():
        return 0, True
    paths = {m: subj_dir / f"{m}.mha" for m in ("cbct", "ct", "mask")}
    if not all(p.is_file() for p in paths.values()):
        return 0, False
    cb = read_volume(paths["cbct"])
    ct = read_volume(paths["ct"])
    mk = read_volume(paths["mask"])
    cb = center_crop_pad(np.clip(cb, HU_MIN, HU_MAX), size)
    ct = center_crop_pad(np.clip(ct, HU_MIN, HU_MAX), size)
    mk = center_crop_pad(mk, size)
    mk = (mk > 0.5).astype(np.float32)
    arr = np.stack([cb, ct, mk], axis=0).astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, arr)
    return arr.nbytes, True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--anatomy", nargs="+", default=["AB"])
    a = ap.parse_args()

    src = pathlib.Path(a.src) / "synthRAD2025_Task2_Train" / "Task2"
    dst_root = pathlib.Path(a.dst) / "train" / "n5"
    total_b = n_ok = n_skip = 0
    ranges: dict[str, list[float]] = {}
    t0 = time.time()
    for anat in a.anatomy:
        subs = sorted([p for p in (src / anat).iterdir() if p.is_dir()])
        for i, s in enumerate(subs):
            nb, ok = convert_one(s, dst_root / anat / f"{s.name}.npy", a.size)
            if ok:
                ranges[s.name] = [HU_MIN, HU_MAX]
                total_b += nb; n_ok += 1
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
