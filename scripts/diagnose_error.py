#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""diagnose_error.py — 误差诊断：按组织 / 按到体轮廓距离 / 偏差 vs 散度。

用法：
    ..\CBCT2CT_2.5D\.venv\Scripts\python.exe scripts\diagnose_error.py ^
      --ablation AB HN TH --runs eval_results

输出（stdout）：
    1) 各组织的体素占比、误差占比、MAE、平均偏差（sCT−GT）
    2) 按到体轮廓距离分段的 MAE / 占比
    3) |e|<=50 比例、P90、最差 5% 体素贡献
    4) per-tissue 去偏后的 MAE（oracle 校准上限参考）
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from scipy.ndimage import distance_transform_edt

CLASSES = ["air", "fat", "soft", "bone"]
BANDS = [(0, 3), (3, 6), (6, 12), (12, 1e9)]


def classes_of(gt: np.ndarray) -> np.ndarray:
    c = np.full(gt.shape, -1, np.int8)
    c[gt < -800] = 0
    c[(gt >= -800) & (gt < -50)] = 1
    c[(gt >= -50) & (gt <= 200)] = 2
    c[gt > 200] = 3
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="eval_results")
    ap.add_argument("--ablation", nargs="+", default=["AB", "HN", "TH"])
    ap.add_argument("--pattern", default="SR2025_{anat}_comp_TEST26")
    a = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]
    for anat in a.ablation:
        vdir = root / a.runs / a.pattern.format(anat=anat) / "volumes"
        if not vdir.is_dir():
            print(f"[skip] {vdir}")
            continue
        subjs = [r["subj_id"] for r in
                 json.loads((vdir.parent / "metrics.json").read_text())["rows"]]

        ae = {k: 0.0 for k in CLASSES}
        n = {k: 0 for k in CLASSES}
        bias = {k: 0.0 for k in CLASSES}
        bae = [0.0] * len(BANDS)
        bn = [0] * len(BANDS)
        tot_ae = tot_n = within50 = 0
        all_err = []

        for s in subjs:
            pred = np.load(vdir / f"{s}_sct.npy").astype(np.float64)
            gt = np.load(vdir / f"{s}_gt.npy").astype(np.float64)
            m = np.load(vdir / f"{s}_mask.npy") > 0
            d = np.abs(pred - gt)
            e = pred - gt
            cls = classes_of(gt)
            for i, k in enumerate(CLASSES):
                sel = m & (cls == i)
                cnt = int(sel.sum())
                if cnt:
                    ae[k] += float(d[sel].sum())
                    bias[k] += float(e[sel].sum())
                    n[k] += cnt
            dist = distance_transform_edt(m, sampling=(3.0, 1.75, 1.75))
            for bi, (lo, hi) in enumerate(BANDS):
                sel = m & (dist >= lo) & (dist < hi)
                cnt = int(sel.sum())
                if cnt:
                    bae[bi] += float(d[sel].sum())
                    bn[bi] += cnt
            tot_ae += float(d[m].sum())
            tot_n += int(m.sum())
            within50 += int((d[m] <= 50).sum())
            all_err.append(d[m])

        e = np.concatenate(all_err)
        print(f"\n=== {anat}: pooled MAE {tot_ae / tot_n:.1f} HU | "
              f"|e|<=50 {within50 / tot_n * 100:.1f}% | P90 {np.percentile(e, 90):.0f} HU | "
              f"worst5% -> {np.sort(e)[-max(1, len(e) // 20):].sum() / e.sum() * 100:.0f}% of error")
        print(" class  vox%  err%    MAE     bias")
        for k in CLASSES:
            if n[k]:
                print(f" {k:5s} {n[k] / tot_n * 100:5.1f} {ae[k] / tot_ae * 100:5.1f} "
                      f"{ae[k] / n[k]:7.1f} {bias[k] / n[k]:+7.1f}")
        print(" dist   vox%  err%    MAE")
        for bi, (lo, hi) in enumerate(BANDS):
            if bn[bi]:
                print(f" {lo:>2.0f}-{hi:<5.0f} {bn[bi] / tot_n * 100:5.1f} "
                      f"{bae[bi] / tot_ae * 100:5.1f} {bae[bi] / bn[bi]:7.1f}")


if __name__ == "__main__":
    main()
