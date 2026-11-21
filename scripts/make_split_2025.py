#!/usr/bin/env python3
"""make_split_2025.py — 为 SynthRAD2025 缓存生成 train/val/test 划分。

按解剖分层，默认 80/10/10，seed 42。输出结构与 2023 的 split 文件一致
（train / val / test / anatomy），可直接给 train_unet.py --split_file 用。

用法：
    python scripts/make_split_2025.py \
      --cache_dir D:/.../SynthRAD2025_Task2/cache256 \
      --out splits/seed42_2025_777.json
"""
from __future__ import annotations

import argparse
import json
import pathlib

import torch

ANATOMIES = ("HN", "TH", "AB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anatomy", nargs="+", default=list(ANATOMIES))
    ap.add_argument("--val_ratio", type=float, default=0.10)
    ap.add_argument("--test_ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    root = pathlib.Path(a.cache_dir) / "train" / "n5"
    split = {"seed": a.seed, "train": [], "val": [], "test": [], "anatomy": {}}
    g = torch.Generator().manual_seed(a.seed)

    for anat in a.anatomy:
        files = sorted((root / anat).glob("*.npy"))
        if not files:
            print(f"[warn] {anat}: 没有 .npy")
            continue
        ids = [f.stem for f in files]
        perm = torch.randperm(len(ids), generator=g).tolist()
        ids = [ids[p] for p in perm]
        n_val = max(1, int(round(len(ids) * a.val_ratio)))
        n_test = max(1, int(round(len(ids) * a.test_ratio)))
        n_train = len(ids) - n_val - n_test
        split["train"] += ids[:n_train]
        split["val"] += ids[n_train:n_train + n_val]
        split["test"] += ids[n_train + n_val:]
        for s in ids:
            split["anatomy"][s] = anat
        print(f"[{anat}] {len(ids)} -> train {n_train} / val {n_val} / test {n_test}")

    assert len(split["train"]) + len(split["val"]) + len(split["test"]) == len(split["anatomy"])
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(f"[write] {out}  total={len(split['anatomy'])}")


if __name__ == "__main__":
    main()
