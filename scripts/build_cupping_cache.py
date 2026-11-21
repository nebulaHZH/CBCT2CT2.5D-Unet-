# -*- coding: utf-8 -*-
"""把杯状校正应用到缓存，生成新的训练缓存 cache256_cup。"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

BASE = pathlib.Path(r"D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2")


def apply_fixed(cb: np.ndarray, m: np.ndarray, curve: np.ndarray, bins: int = 12):
    out = cb.copy()
    ys, xs = np.mgrid[0:cb.shape[1], 0:cb.shape[2]]
    for z in range(cb.shape[0]):
        mz = m[z] > 0.5
        if mz.sum() < 200:
            continue
        cy, cx = ys[mz].mean(), xs[mz].mean()
        r = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
        rmax = r[mz].max()
        if rmax <= 1:
            continue
        rb = (r / rmax * bins).astype(int).clip(0, bins - 1)
        out[z][mz] = out[z][mz] - curve[rb[mz]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="cache256_org")
    ap.add_argument("--dst", default="cache256_cup")
    ap.add_argument("--curve", default=r"D:\0_docs\huhengzhang\code\CBCT2CT_UNet\results\cupping_curve_AB.json")
    ap.add_argument("--anatomies", default="AB,HN,TH")
    a = ap.parse_args()

    curve = np.array(json.load(open(a.curve, encoding="utf-8")))
    bins = len(curve)
    tot = 0
    for anat in a.anatomies.split(","):
        src = BASE / a.src / "train" / "n5" / anat
        dst = BASE / a.dst / "train" / "n5" / anat
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted(src.glob("*.npy"))
        for i, f in enumerate(files, 1):
            out = dst / f.name
            if out.exists():
                continue
            arr = np.load(f)
            cb = arr[0].astype(np.float32)
            m = arr[2] > 0.5
            cb_c = apply_fixed(cb, m, curve, bins)
            np.save(out, np.stack([cb_c, arr[1].astype(np.float32), arr[2].astype(np.float32)]))
            tot += 1
            if i % 50 == 0:
                print(f"  {anat}: {i}/{len(files)}", flush=True)
        print(f"[{anat}] done, {len(files)} files", flush=True)
    print("total written:", tot)


if __name__ == "__main__":
    main()
