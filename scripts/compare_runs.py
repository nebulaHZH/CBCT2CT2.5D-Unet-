#!/usr/bin/env python3
"""compare_runs.py — 把多次评估结果整理成可对比的表格（全卷 + 体内双口径）。

输入是 scripts/eval_unet.py 产出的目录（含 volumes/ 与 metrics.json）。
除了均值，还对**同一批受试者**做逐例配对检验（Wilcoxon signed-rank），
因为 128 与 256 是在完全相同的 train/val/test 划分上跑的，逐例配对才用得上。

用法：
    python scripts/compare_runs.py \
      --run "UNet256=eval_results/FIXED_UNet256_TEST36" \
      --run "UNet128=eval_results/FIXED_UNet128_TEST36" \
      --out results/COMPARISON_128_vs_256.md
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.formal_metrics import evaluate_dir  # noqa: E402

ANATS = ("BRAIN", "PELVIS", "ALL")


def collect(name: str, d: pathlib.Path) -> dict:
    meta = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    whole = evaluate_dir(d / "volumes")          # [(name, anat, {wp,ws,wm,bp,bs,bm,mae})]
    per_subject = {n: m for n, _, m in whole}
    body = {r["subj_id"]: r for r in meta["rows"]}
    out = {"name": name, "dir": str(d), "meta": meta,
           "whole": per_subject, "body": body}
    return out


def agg(run: dict) -> dict:
    res = {}
    for anat in ANATS:
        w = [m for n, m in run["whole"].items()
             if anat == "ALL" or run["body"][n]["anatomy"] == anat]
        if not w:
            continue
        res[anat] = {
            "n": len(w),
            "whole_psnr": float(np.nanmean([m["wp"] for m in w])),
            "whole_ssim": float(np.nanmean([m["ws"] for m in w])),
            "whole_msssim": float(np.nanmean([m["wm"] for m in w])),
            "body_psnr": float(np.nanmean([m["bp"] for m in w])),
            "body_ssim": float(np.nanmean([m["bs"] for m in w])),
            "body_msssim": float(np.nanmean([m["bm"] for m in w])),
            "body_mae": float(np.nanmean([m["mae"] for m in w])),
        }
    return res


def wilcoxon_paired(a: dict, b: dict, key: str) -> tuple[float, float]:
    """逐例配对 Wilcoxon；返回 (statistic, p)。样本不足时返回 nan。"""
    common = sorted(set(a["body"]) & set(b["body"]))
    x = np.array([a["body"][s][key] for s in common], dtype=float)
    y = np.array([b["body"][s][key] for s in common], dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (x != y)
    if ok.sum() < 6:
        return float("nan"), float("nan")
    try:
        from scipy.stats import wilcoxon
        r = wilcoxon(x[ok], y[ok])
        return float(r.statistic), float(r.pvalue)
    except Exception:
        return float("nan"), float("nan")


def fmt(v: float, nd: int = 2) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="NAME=评估目录，可重复；NAME 顺序即表格列顺序")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="128 vs 256 分辨率对照（同一 train/val/test）")
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        name, _, d = spec.partition("=")
        p = pathlib.Path(d)
        if not (p / "metrics.json").is_file():
            raise SystemExit(f"缺少 {p/'metrics.json'}，先跑 scripts/eval_unet.py")
        runs.append(collect(name, p))

    aggs = [agg(r) for r in runs]
    base = runs[0]["name"]

    lines: list[str] = []
    lines.append(f"# {args.title}\n")
    lines.append(f"生成时间：{__import__('datetime').datetime.now():%Y-%m-%d %H:%M}\n")

    # ---- 设置 ----
    lines.append("## 评估设置\n")
    lines.append("| 项 | " + " | ".join(r["name"] for r in runs) + " |")
    lines.append("|---|" + "---|" * len(runs))
    rows_meta = [
        ("评估子集", lambda r: r["meta"].get("subset", "?")),
        ("受试者数", lambda r: str(len(r["meta"]["rows"]))),
        ("分辨率", lambda r: str(r["meta"].get("spatial_size", "?"))),
        ("缓存", lambda r: pathlib.Path(r["meta"].get("cache_dir", "?")).name),
    ]
    for label, fn in rows_meta:
        lines.append(f"| {label} | " + " | ".join(fn(r) for r in runs) + " |")

    # ---- 主表 ----
    metrics = [
        ("全卷 PSNR (dB)", "whole_psnr", 2, True),
        ("全卷 SSIM", "whole_ssim", 3, True),
        ("全卷 MS-SSIM", "whole_msssim", 3, True),
        ("体内 PSNR (dB)", "body_psnr", 2, True),
        ("体内 SSIM", "body_ssim", 3, True),
        ("体内 MS-SSIM", "body_msssim", 3, True),
        ("体内 MAE (HU)", "body_mae", 1, False),
    ]
    for anat in ANATS:
        if any(anat not in a for a in aggs):
            continue
        lines.append(f"\n## {anat}\n")
        lines.append("| 指标 | " + " | ".join(r["name"] for r in runs) + " | 差值 |")
        lines.append("|---|---:|" + "---:|" * (len(runs) - 1) + "---:|")
        for label, key, nd, higher_better in metrics:
            vals = [a[anat][key] for a in aggs]
            cells = " | ".join(fmt(v, nd) for v in vals)
            delta = vals[-1] - vals[0]
            sign = "↑" if (delta > 0) == higher_better else "↓"
            lines.append(f"| {label} | {cells} | {delta:+.{nd}f} {sign} |")

    # ---- 配对检验 ----
    if len(runs) >= 2:
        lines.append("\n## 逐例配对检验（Wilcoxon signed-rank）\n")
        lines.append(f"对比：**{runs[0]['name']} vs {runs[1]['name']}**，同一批受试者逐例配对。\n")
        lines.append("| 指标 | 方向 | p 值 | 显著 (p<0.05) |")
        lines.append("|---|---|---:|:--:|")
        for label, key in (("体内 PSNR", "psnr_body"), ("体内 MAE (HU)", "mae_body_hu")):
            stat, p = wilcoxon_paired(runs[0], runs[1], key)
            better = "后者更好" if key == "psnr_body" else "后者更低更好"
            lines.append(f"| {label} | {better} | {fmt(p, 4)} | {'是' if p < 0.05 else '否'} |")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- 同时存一份 CSV ----
    csv_path = out.with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "anatomy", "n", "whole_psnr", "whole_ssim", "whole_msssim",
                    "body_psnr", "body_ssim", "body_msssim", "body_mae_hu"])
        for r, a in zip(runs, aggs):
            for anat in ANATS:
                if anat in a:
                    d = a[anat]
                    w.writerow([r["name"], anat, d["n"],
                                f"{d['whole_psnr']:.4f}", f"{d['whole_ssim']:.4f}",
                                f"{d['whole_msssim']:.4f}", f"{d['body_psnr']:.4f}",
                                f"{d['body_ssim']:.4f}", f"{d['body_msssim']:.4f}",
                                f"{d['body_mae']:.2f}"])
    print("\n".join(lines))
    print(f"\n[write] {out}\n[write] {csv_path}")


if __name__ == "__main__":
    main()
