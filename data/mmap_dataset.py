#!/usr/bin/env python3
"""mmap_dataset.py — 读取 data/prepare_memmap.py 产出的 .npy 缓存。

与 CachedVolDataset 的行为逐项对齐（整卷 min-max、固定 HU 窗、随机滑窗、
可选增广），区别只在于：用 np.load(mmap_mode="r") 只把需要的切片读进内存，
而不是把整卷 160 MB 反序列化出来。

单个文件布局：(3, D, H, W) float32，通道 0/1/2 = cbct / ct / mask。
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch
from torch.utils.data import Dataset

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN


class MmapVolDataset(Dataset):
    def __init__(
        self,
        root,
        modality=("cbct", "ct"),
        anatomy=("BRAIN", "PELVIS"),
        n_slices: int | None = 5,
        transform=None,
        random_window: bool = True,
        hu_min: float = HU_MIN,
        hu_max: float = HU_MAX,
        **_ignored,
    ) -> None:
        base = pathlib.Path(root)
        files: list[pathlib.Path] = []
        for anat in anatomy:
            d = base / anat.upper()
            if d.is_dir():
                files.extend(sorted(d.glob("*.npy")))
        self.files = sorted(set(files))
        self.n_slices = n_slices
        self.transform = transform
        self.random_window = bool(random_window)
        self.hu_min, self.hu_max = hu_min, hu_max
        self.modality = list(modality)

        stats_path = base / "cbct_range.json"
        self.cb_range: dict[str, list[float]] = (
            json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
        )
        print(f"[MmapVolDataset] {len(self.files)} subjects | modality: {self.modality} | "
              f"n_slices: {self.n_slices}")

    def __len__(self) -> int:
        return len(self.files)

    @property
    def subject_dirs(self) -> list[pathlib.Path]:
        return self.files

    def __getitem__(self, idx: int) -> dict:
        p = self.files[idx]
        arr = np.load(p, mmap_mode="r")          # (3, D, H, W)，不整体读入
        D = int(arr.shape[1])
        n = self.n_slices if self.n_slices is not None else D
        n = min(n, D)
        if self.random_window and D > n:
            start = int(torch.randint(0, D - n + 1, (1,)).item())
        else:
            start = max(0, (D - n) // 2)
        w = np.array(arr[:, start:start + n])    # 只复制这 n 层
        del arr

        cb = torch.from_numpy(w[0])
        ct = torch.from_numpy(w[1])
        mk = torch.from_numpy(w[2])

        rng = self.cb_range.get(p.stem)
        lo, hi = (rng[0], rng[1]) if rng else (float(cb.min()), float(cb.max()))
        cb01 = (cb - lo) / max(hi - lo, 1e-6)    # 与原实现一致：整卷 min-max
        cb01 = cb01 * mk

        ct01 = torch.clamp(ct, self.hu_min, self.hu_max)
        ct01 = (ct01 - self.hu_min) / (self.hu_max - self.hu_min)
        ct01 = ct01 * mk

        data: dict = {"subj_id": p.stem, "mask": mk, "cbct": cb01, "ct": ct01}
        if self.transform is not None:
            data = self.transform(data)
        return data
