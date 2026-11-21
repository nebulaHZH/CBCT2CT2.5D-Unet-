# -*- coding: utf-8 -*-
"""用 TotalSegmentator 给 GT CT 打器官标签，缓存成 256 网格的 npy。

产出：cache_ts/<anatomy>/<sid>.npy  shape (D, 256, 256) uint8，值为器官 id（0=背景）
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

RAW = pathlib.Path(r"D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2\extracted"
                   r"\synthRAD2025_Task2_Train\Task2")
CACHE = pathlib.Path(r"D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2\cache256_org\train\n5")
OUT = pathlib.Path(r"D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2\cache_ts")
TMP = pathlib.Path(r"D:\tmp\ts_run")
TS = r"D:\tmp\ts_venv\Scripts\TotalSegmentator.exe"


def to256(vol: np.ndarray, size: int = 256) -> np.ndarray:
    """(D,H,W) -> (D,size,size)，逐层最近邻（标签必须用最近邻，不能插值）。"""
    t = torch.from_numpy(vol.astype(np.float32))[:, None]      # (D,1,H,W)
    y = F.interpolate(t, size=(size, size), mode="nearest")
    return y[:, 0].numpy().round().astype(np.uint8)


def run_one(sid: str, anat: str, force: bool = False) -> bool:
    out = OUT / anat / f"{sid}.npy"
    if out.exists() and not force:
        return True
    src = RAW / anat / sid / "ct.mha"
    if not src.exists():
        print(f"[skip] {sid}: 无 ct.mha")
        return False

    work = TMP / sid
    work.mkdir(parents=True, exist_ok=True)
    nii = work / "ct.nii.gz"
    seg = work / "seg.nii.gz"
    if not nii.exists():
        sitk.WriteImage(sitk.ReadImage(str(src)), str(nii))
    if not seg.exists():
        r = subprocess.run([TS, "-i", str(nii), "-o", str(seg), "--fast", "--ml"],
                           capture_output=True, text=True)
        if r.returncode != 0 or not seg.exists():
            print(f"[fail] {sid}: {r.stderr[-200:]}")
            return False

    img = sitk.GetArrayFromImage(sitk.ReadImage(str(seg)))   # (D,H,W)
    vol = to256(img)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, vol)
    print(f"[ok] {sid} 标签 {img.max()} 类", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anatomy", default="AB")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    cache_dir = CACHE / a.anatomy
    sids = sorted(p.stem for p in cache_dir.glob("*.npy"))[: a.n]
    print(f"{a.anatomy}: 处理 {len(sids)} 例")
    ok = 0
    for i, sid in enumerate(sids, 1):
        print(f"--- [{i}/{len(sids)}] {sid}", flush=True)
        if run_one(sid, a.anatomy, a.force):
            ok += 1
    print(f"完成 {ok}/{len(sids)}")


if __name__ == "__main__":
    main()
