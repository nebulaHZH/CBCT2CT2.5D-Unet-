#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seg_metrics.py — 用官方 SynthRAD2025 的结构分割协议（TotalSegmentator total_3mm）
计算 sCT 相对参考 CT 的 mDice 与 HD95。

官方定义（见 synthrad2025 的 Metrics & Ranking 页）：
  对变形后的参考 CT 与 submitted sCT 分别做解剖结构分割（TotalSegmentator / nnU-Net），
  在**每个部位指定的一组结构**上算 multiclass Dice 与 95% 分位 Hausdorff 距离，再对所有结构取平均。

本脚本用与官方相同的模型（Dataset297_TotalSegmentator_total_3mm_1559subj，即 task=total）
和相同的结构编号表；差异只在：官方在服务端跑，我们本地跑，且只覆盖本地测试子集。

用法：
    D:\\tmp\\ts_venv\\Scripts\\python.exe scripts\\seg_metrics.py \
        --pred_dir predictions/diag_AB_reg_w1 --anatomy AB --split splits/seed42_2025_AB.json \
        --limit 2
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time

os.environ.setdefault("TOTALSEG_HOME_DIR", r"D:\tmp\sr25_eval\.totalsegmentator")

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

# 官方 segmentation_metrics.py 里的结构表（117 类 total 模型的编号）
CLASSES_TO_USE = {
    "AB": [2, 3, 5, 6, *range(10, 15), *range(26, 51), 51, 79, *range(92, 116), 116],
    "HN": [15, 16, 17, *range(26, 51), 79, 90, 91],
    "TH": [2, 3, 5, 6, *range(10, 15), *range(26, 51), 51, 79, *range(92, 116), 116],
}

RAW_ROOT = pathlib.Path(
    r"D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2\extracted"
    r"\synthRAD2025_Task2_Train\Task2"
)


def load_case_spacing(anatomy: str, subj: str) -> tuple[tuple[float, float, float], int, int]:
    """从原始 CBCT 读物理尺寸，推出预测用的 spacing（预测是 256×256 的等尺寸重采样）。"""
    img = sitk.ReadImage(str(RAW_ROOT / anatomy / subj / "cbct.mha"))
    sx, sy, sz = img.GetSpacing()
    nx, ny, _ = img.GetSize()
    return (sx * nx / 256.0, sy * ny / 256.0, sz), nx, ny


def to_sitk(arr_zyx: np.ndarray, spacing) -> sitk.Image:
    img = sitk.GetImageFromArray(arr_zyx.astype(np.float32))   # (z, y, x)
    img.SetSpacing((float(spacing[0]), float(spacing[1]), float(spacing[2])))
    return img


def dice(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = a.sum(), b.sum()
    if na + nb == 0:
        return float("nan")
    return 2.0 * np.logical_and(a, b).sum() / (na + nb)


def surface(mask: np.ndarray) -> np.ndarray:
    """边界体素：本身为 1 且 6 邻域内存在 0。"""
    er = ndimage.binary_erosion(mask, ndimage.generate_binary_structure(3, 1), border_value=0)
    return mask & ~er


def hd95(a: np.ndarray, b: np.ndarray, spacing) -> float:
    sa, sb = surface(a), surface(b)
    if sa.sum() == 0 or sb.sum() == 0:
        return float("nan")
    da = ndimage.distance_transform_edt(~sa, sampling=spacing)
    db = ndimage.distance_transform_edt(~sb, sampling=spacing)
    d1 = da[sb]
    d2 = db[sa]
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def segment(nii_in: pathlib.Path, nii_out: pathlib.Path) -> None:
    from totalsegmentator.python_api import totalsegmentator
    totalsegmentator(
        str(nii_in), str(nii_out),
        ml=True, task="total", device="gpu",
        quiet=True, nr_thr_saving=1,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--anatomy", required=True, choices=["AB", "HN", "TH"])
    ap.add_argument("--split", default="", help="划分文件；给了就只评估 test 子集")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 例（试跑用）")
    ap.add_argument("--out", default="", help="逐例结果 csv")
    a = ap.parse_args()

    vdir = pathlib.Path(a.pred_dir) / "volumes"
    files = sorted(vdir.glob("*_sct.npy"))
    if not files:
        sys.exit(f"没有预测：{vdir}")

    if a.split:
        split = json.loads(pathlib.Path(a.split).read_text(encoding="utf-8"))
        wanted = set(split.get("test", []))
        files = [f for f in files if f.name.replace("_sct.npy", "") in wanted]
    if a.limit:
        files = files[: a.limit]
    subjects = [f.name.replace("_sct.npy", "") for f in files]
    print(f"[seg] {a.anatomy}: {len(subjects)} 例")

    cls_list = CLASSES_TO_USE[a.anatomy]
    rows = []
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="segm_"))

    for i, (f, subj) in enumerate(zip(files, subjects), 1):
        t0 = time.time()
        sct = np.load(f)
        gt = np.load(vdir / f"{subj}_gt.npy")
        spacing, _, _ = load_case_spacing(a.anatomy, subj)

        p_sct = tmp / f"{subj}_sct.nii.gz"
        p_gt = tmp / f"{subj}_gt.nii.gz"
        sitk.WriteImage(to_sitk(sct, spacing), str(p_sct))
        sitk.WriteImage(to_sitk(gt, spacing), str(p_gt))

        seg_sct_p = tmp / f"{subj}_sct_seg.nii.gz"
        seg_gt_p = tmp / f"{subj}_gt_seg.nii.gz"
        segment(p_sct, seg_sct_p)
        segment(p_gt, seg_gt_p)

        s_seg = sitk.GetArrayFromImage(sitk.ReadImage(str(seg_sct_p)))
        g_seg = sitk.GetArrayFromImage(sitk.ReadImage(str(seg_gt_p)))
        # TotalSegmentator 会重采样到 3 mm 等轴网格，用它的 spacing 算 HD95
        seg_img = sitk.ReadImage(str(seg_sct_p))
        sp = seg_img.GetSpacing()[::-1]      # sitk (x,y,z) -> numpy (z,y,x)

        ds, hs = [], []
        body = np.load(vdir / f"{subj}_mask.npy") > 0
        for c in cls_list:
            m1 = (s_seg == c) & body
            m2 = (g_seg == c) & body
            if m2.sum() == 0:          # 官方口径：GT 里没有这个结构就不计入
                continue
            ds.append(dice(m1, m2))
            hs.append(hd95(m1, m2, sp))
        ds = [d for d in ds if not np.isnan(d)]
        hs = [h for h in hs if not np.isnan(h)]

        r = {"subj": subj,
             "mdice": float(np.mean(ds)) if ds else float("nan"),
             "hd95": float(np.mean(hs)) if hs else float("nan"),
             "n_struct": len(ds),
             "seconds": round(time.time() - t0, 1)}
        rows.append(r)
        print(f"[{i}/{len(files)}] {subj}  mDice={r['mdice']:.4f}  HD95={r['hd95']:.2f} mm  "
              f"({r['n_struct']} 结构, {r['seconds']}s)", flush=True)

    md = [r["mdice"] for r in rows if not np.isnan(r["mdice"])]
    hd = [r["hd95"] for r in rows if not np.isnan(r["hd95"])]
    print("\n=== 汇总 ===")
    print(f"{a.anatomy}  n={len(rows)}  mDice={np.mean(md):.4f} ± {np.std(md):.4f}  "
          f"HD95={np.mean(hd):.2f} ± {np.std(hd):.2f} mm")

    if a.out:
        import csv
        with open(a.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("csv:", a.out)


if __name__ == "__main__":
    main()
