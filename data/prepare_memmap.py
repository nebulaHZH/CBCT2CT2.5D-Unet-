#!/usr/bin/env python3
"""prepare_memmap.py — 把 .pt 缓存转成可 memmap 的 .npy，训练时只读需要的切片。

为什么要做
----------
D 盘是机械硬盘（~150 MB/s），real_cache256 有 37 GB，装不进 31.7 GB 内存，
所以每个训练步都要从盘上整卷读 4×160 MB ≈ 640 MB，而实际只用 5 层切片
（≈1.3 MB）——浪费约 100 倍。实测 256 分辨率下 2.9 s/step，15000 步要 12 小时。

改成 (3, D, H, W) 的 .npy 后可以用 np.load(mmap_mode="r") 只取需要的层，
每步 I/O 从 640 MB 降到 ~16 MB，训练时间预计降到 1–2 小时。

布局：{dst}/{ANAT}/{subj}.npy，shape (3, D, H, W) = [cbct, ct, mask]，float32。

用法：
    python data/prepare_memmap.py ^
      --src ../CBCT2CT_2.5D/data/real_cache256 --dst ../CBCT2CT_2.5D/data/real_cache256_mm
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

KEYS = ("cbct", "ct", "mask")


def convert_one(src: pathlib.Path, dst: pathlib.Path) -> tuple[int, list[float]]:
    """返回 (字节数, [cbct_min, cbct_max])。cbct 的 min/max 必须是**整卷**的，
    因为原 CachedVolDataset 就是按整卷做 min-max 归一化后再切窗。"""
    if dst.exists():
        arr = np.load(dst, mmap_mode="r")
        c = arr[0]
        return 0, [float(c.min()), float(c.max())]
    d = torch.load(str(src), map_location="cpu", weights_only=False, mmap=False)
    if d["mask"].ndim == 4:
        raise ValueError(f"{src} 是多窗缓存 (K,5,H,W)，不支持")
    cb = d["cbct"].float()
    stats = [float(cb.min()), float(cb.max())]
    arr = np.stack([d[k].float().numpy() for k in KEYS], axis=0).astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, arr)
    return arr.nbytes, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help=".pt 缓存根（含 train/n5/{BRAIN,PELVIS}）")
    ap.add_argument("--dst", required=True, help="输出根（同样结构）")
    ap.add_argument("--anatomy", nargs="+", default=["BRAIN", "PELVIS"])
    ap.add_argument("--n_slices", type=int, default=5)
    a = ap.parse_args()

    src_root = pathlib.Path(a.src) / "train" / f"n{a.n_slices}"
    dst_root = pathlib.Path(a.dst) / "train" / f"n{a.n_slices}"
    total_bytes = 0
    stats: dict[str, list[float]] = {}
    t0 = time.time()
    for anat in a.anatomy:
        files = sorted((src_root / anat).glob("*.pt"))
        done = 0
        for f in files:
            nbytes, st = convert_one(f, dst_root / anat / f"{f.stem}.npy")
            total_bytes += nbytes
            stats[f.stem] = st
            done += 1
            if done % 40 == 0:
                el = time.time() - t0
                print(f"  [{anat}] {done}/{len(files)}  "
                      f"{total_bytes/1e9:.1f} GB written  {el/60:.1f} min", flush=True)
        print(f"[{anat}] {done} subjects -> {dst_root/anat}  "
              f"({time.time()-t0:.0f}s total)", flush=True)

    (dst_root / "cbct_range.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[done] {total_bytes/1e9:.1f} GB in {(time.time()-t0)/60:.1f} min; "
          f"stats -> {dst_root/'cbct_range.json'}")


if __name__ == "__main__":
    main()
