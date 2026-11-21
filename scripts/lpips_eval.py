#!/usr/bin/env python3
"""lpips_eval.py — 在统一网格上算 LPIPS（感知指标），用来检验"回归 vs 扩散"的
经典权衡：回归赢 PSNR/MAE，扩散常常赢 LPIPS。

只在体内区域比较（体外两侧都置 0，差异自然消失），所有预测统一上采样到参考网格。

用法：
    python scripts/lpips_eval.py --ref eval_results/FIXED_UNet256_TEST36 ^
      --run "UNet256=eval_results/FIXED_UNet256_TEST36" ^
      --run "UNet128=eval_results/FIXED_UNet128_TEST36" ^
      --run "Diffusion128=../CBCT2CT_2.5D/eval_results/FULL72_D" ^
      --out results/LPIPS_TEST36.md
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

# 允许 `python scripts/lpips_eval.py` 直接运行（此时 sys.path[0] 是 scripts/）
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.formal_metrics import HU_MAX, HU_MIN, R as HU_RANGE  # noqa: E402


def to01(hu: np.ndarray) -> np.ndarray:
    return (np.clip(hu, HU_MIN, HU_MAX) - HU_MIN) / HU_RANGE


def resample(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if arr.shape[-2:] == size:
        return arr
    t = torch.from_numpy(arr.astype(np.float32))[:, None]
    t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
    return t[:, 0].numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--net", default="alex")
    a = ap.parse_args()

    import lpips
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metric = lpips.LPIPS(net=a.net, verbose=False).to(dev).eval()
    for p in metric.parameters():
        p.requires_grad_(False)

    ref = pathlib.Path(a.ref)
    specs = [(s.split("=", 1)[0], pathlib.Path(s.split("=", 1)[1])) for s in a.run]
    out_rows: dict[str, dict[str, list[float]]] = {}

    for name, d in specs:
        per_anat: dict[str, list[float]] = {"BRAIN": [], "PELVIS": []}
        for rf in sorted((ref / "volumes").glob("*_gt.npy")):
            subj = rf.name[: -len("_gt.npy")]
            pf = d / "volumes" / f"{subj}_sct.npy"
            if not pf.is_file():
                continue
            gt = np.load(rf).astype(np.float32)
            mk = (np.load(ref / "volumes" / f"{subj}_mask.npy") > 0).astype(np.float32)
            pred = resample(np.load(pf).astype(np.float32), gt.shape[-2:])
            pred = np.where(mk > 0, pred, HU_MIN)
            g01, s01 = to01(gt) * mk, to01(pred) * mk

            vals = []
            zs = [z for z in range(g01.shape[0]) if mk[z].sum() > 0]
            for i in range(0, len(zs), a.batch):
                idx = zs[i:i + a.batch]
                g = torch.from_numpy(g01[idx]).unsqueeze(1).repeat(1, 3, 1, 1).to(dev)
                s = torch.from_numpy(s01[idx]).unsqueeze(1).repeat(1, 3, 1, 1).to(dev)
                g = g * 2 - 1
                s = s * 2 - 1
                with torch.no_grad():
                    vals.extend(metric(s, g).flatten().tolist())
            anat = "BRAIN" if subj.startswith("2B") else "PELVIS"
            per_anat[anat].append(float(np.mean(vals)))
        out_rows[name] = per_anat
        print(f"[lpips] {name}: " + "  ".join(
            f"{k}={np.mean(v):.4f}" for k, v in per_anat.items() if v), flush=True)

    lines = ["# 感知指标 LPIPS（统一 256 网格，test 36）\n",
             "越低越好。注意：LPIPS 用 ImageNet 特征，对医学图像只是**粗略**的感知代理。\n",
             "| 模型 | BRAIN | PELVIS | ALL |", "|---|---:|---:|---:|"]
    for name, d in out_rows.items():
        allv = d["BRAIN"] + d["PELVIS"]
        lines.append(f"| {name} | {np.mean(d['BRAIN']):.4f} | {np.mean(d['PELVIS']):.4f} | "
                     f"{np.mean(allv):.4f} |")
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(out_rows, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
