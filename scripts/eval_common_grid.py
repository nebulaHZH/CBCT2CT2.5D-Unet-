#!/usr/bin/env python3
"""eval_common_grid.py — 在**统一网格**上比较不同分辨率的模型，消除分辨率伪影。

问题：128 模型是在 128×128 网格上评估的，它的 GT 是 256 GT 降采样来的
（高频被抹掉），PSNR/SSIM 天然偏高；MS-SSIM 更是在不同尺度集合上算的，
128 的 MS-SSIM 直接不可比。

做法：把所有模型的预测上采样到参考网格（默认 256），再与**同一张 256 GT**
比较。这是跨分辨率比较唯一站得住的口径。

用法：
    python scripts/eval_common_grid.py ^
      --ref eval_results/FIXED_UNet256_TEST36 ^
      --run "UNet256=eval_results/FIXED_UNet256_TEST36" ^
      --run "UNet128=eval_results/FIXED_UNet128_TEST36" ^
      --out results/COMPARISON_COMMON_GRID_256.md
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.formal_metrics import HU_MIN, slice_metrics, to01  # noqa: E402

ANATS = ("BRAIN", "PELVIS", "ALL")


def resample_to(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """(D,H,W) 双线性缩放到 size。"""
    if arr.shape[-2:] == size:
        return arr
    t = torch.from_numpy(arr.astype(np.float32))[:, None]          # (D,1,H,W)
    t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
    return t[:, 0].numpy()


def eval_run(pred_dir: pathlib.Path, ref_dir: pathlib.Path) -> list[dict]:
    rows: list[dict] = []
    ref_files = sorted((ref_dir / "volumes").glob("*_gt.npy"))
    for rf in ref_files:
        subj = rf.name[: -len("_gt.npy")]
        pf = pred_dir / "volumes" / f"{subj}_sct.npy"
        if not pf.is_file():
            continue
        gt = np.load(rf).astype(np.float64)
        mk = (np.load(ref_dir / "volumes" / f"{subj}_mask.npy") > 0).astype(np.float64)
        sct = resample_to(np.load(pf).astype(np.float64), gt.shape[-2:])
        # 统一到同一口径：体内保留预测，体外置回 HU_MIN（与 formal_metrics 一致）
        sct = np.where(mk > 0, sct, HU_MIN)
        s01, g01 = to01(sct), to01(gt)

        acc = {k: [] for k in ("wp", "ws", "wm", "bp", "bs", "bm", "mae")}
        for z in range(g01.shape[0]):
            if mk[z].sum() == 0:
                continue
            for k, v in zip(acc, slice_metrics(s01[z], g01[z], mk[z])):
                acc[k].append(v)
        anat = "BRAIN" if subj.startswith("2B") else "PELVIS"
        rows.append({"subj": subj, "anatomy": anat,
                     **{k: float(np.nanmean(v)) for k, v in acc.items()}})
    return rows


def agg(rows: list[dict]) -> dict:
    out = {}
    for anat in ANATS:
        sub = rows if anat == "ALL" else [r for r in rows if r["anatomy"] == anat]
        if not sub:
            continue
        out[anat] = {"n": len(sub)}
        for k in ("wp", "ws", "wm", "bp", "bs", "bm", "mae"):
            out[anat][k] = float(np.nanmean([r[k] for r in sub]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="提供 GT 网格的评估目录（应为 256）")
    ap.add_argument("--run", action="append", required=True, help="NAME=目录")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ref = pathlib.Path(a.ref)
    specs = [(s.split("=", 1)[0], pathlib.Path(s.split("=", 1)[1])) for s in a.run]
    results = []
    for name, d in specs:
        print(f"[common-grid] {name} <- {d}", flush=True)
        results.append((name, agg(eval_run(d, ref))))

    lines = ["# 统一 256 网格上的对比（消除分辨率伪影）\n",
             f"参考网格：`{ref}`（GT 为 256×256）。"
             "所有预测（包括 128 模型的上采样结果）都与**同一张 256 GT** 比较。\n"]

    metrics = [("全卷 PSNR (dB)", "wp", 2, True), ("全卷 SSIM", "ws", 3, True),
               ("全卷 MS-SSIM", "wm", 3, True), ("体内 PSNR (dB)", "bp", 2, True),
               ("体内 SSIM", "bs", 3, True), ("体内 MS-SSIM", "bm", 3, True),
               ("体内 MAE (HU)", "mae", 1, False)]
    for anat in ANATS:
        if not all(anat in ag for _, ag in results):
            continue
        lines.append(f"\n## {anat}\n")
        lines.append("| 指标 | " + " | ".join(n for n, _ in results) + " | 差值 |")
        lines.append("|---|---:|" + "---:|" * (len(results) - 1) + "---:|")
        for label, key, nd, hb in metrics:
            vals = [ag[anat][key] for _, ag in results]
            cells = " | ".join("—" if not np.isfinite(v) else f"{v:.{nd}f}" for v in vals)
            delta = vals[-1] - vals[0]
            sign = "↑" if (delta > 0) == hb else "↓"
            lines.append(f"| {label} | {cells} | {delta:+.{nd}f} {sign} |")

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "anatomy", "n", "whole_psnr", "whole_ssim", "whole_msssim",
                    "body_psnr", "body_ssim", "body_msssim", "body_mae_hu"])
        for name, ag in results:
            for anat in ANATS:
                if anat in ag:
                    d = ag[anat]
                    w.writerow([name, anat, d["n"],
                                f"{d['wp']:.4f}", f"{d['ws']:.4f}", f"{d['wm']:.4f}",
                                f"{d['bp']:.4f}", f"{d['bs']:.4f}", f"{d['bm']:.4f}",
                                f"{d['mae']:.2f}"])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
