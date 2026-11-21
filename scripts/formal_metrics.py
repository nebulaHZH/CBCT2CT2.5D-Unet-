#!/usr/bin/env python3
"""formal_metrics.py — 正式评估：双口径（全卷 / 体内）× PSNR / SSIM / MS-SSIM / MAE(HU)。

从评估目录已存盘的 volumes/*.npy 离线计算，无需 GPU、无需重跑推理。
默认按「体内背景置回 HU_MIN」处理（与 --mask_output 的训练产物一致）。

用法：
    .venv\\Scripts\\python.exe -m scripts.formal_metrics --dirs eval_results/cmp_D_fixed100k eval_results/cmp_F_concat36k
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from monai.metrics import PSNRMetric, SSIMMetric

HU_MIN, HU_MAX = -1024.0, 3071.0
R = HU_MAX - HU_MIN

# 标准 MS-SSIM 尺度权重；尺度太少时按已用尺度重新归一化
_MS_W = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]


def msssim(a, b, max_scales=4):
    """多尺度 SSIM（逐尺度 SSIM 的加权几何平均）。

    128x128 图像上标准 5 尺度会缩到 8x8，11x11 窗口不合法，
    所以只在「最短边 >= 11」的尺度上计算，并把权重重新归一化（scale-invariant）。
    """
    vals = []
    x, y = a, b
    for i in range(max_scales):
        if min(x.shape[-2], x.shape[-1]) < 11:
            break
        s = SSIMMetric(data_range=1.0, spatial_dims=2)
        s(x, y)
        vals.append(s.aggregate().item())
        s.reset()
        if i < max_scales - 1:
            x = F.avg_pool2d(x, 2)
            y = F.avg_pool2d(y, 2)
    if not vals:
        return float("nan")
    w = _MS_W[: len(vals)]
    tot = sum(w)
    # SSIM 可以为负（两图局部反相关）；对负数取分数次幂会得到复数，
    # numpy 会静默丢掉虚部并抛 ComplexWarning。标准做法是钳到 eps。
    vals = [max(float(v), 1e-8) for v in vals]
    return float(np.prod([v ** (wi / tot) for v, wi in zip(vals, w)]))


def to01(hu):
    return (np.clip(hu, HU_MIN, HU_MAX) - HU_MIN) / R


def slice_metrics(s01, g01, mz):
    """单层：返回 (whole_psnr, whole_ssim, whole_msssim, body_psnr, body_ssim, body_msssim, body_mae_hu)。"""
    st = torch.from_numpy(s01)[None, None].float()
    gt = torch.from_numpy(g01)[None, None].float()
    mt = torch.from_numpy(mz)[None, None].float()

    def one(a, b):
        p = PSNRMetric(max_val=1.0); p(a, b); pv = p.aggregate().item(); p.reset()
        s = SSIMMetric(data_range=1.0, spatial_dims=2); s(a, b); sv = s.aggregate().item(); s.reset()
        mv = float("nan")
        try:
            mv = msssim(a, b)
        except Exception:
            mv = float("nan")
        return pv, sv, mv

    pw, sw, mw = one(st, gt)

    b = mt > 0
    ysb, xsb = torch.nonzero(b[0, 0] > 0, as_tuple=True)
    if int(b.sum()) == 0:
        return pw, sw, mw, float("nan"), float("nan"), float("nan"), float("nan")
    y0, y1 = int(ysb.min()), int(ysb.max()) + 1
    x0, x1 = int(xsb.min()), int(xsb.max()) + 1
    pb, sb, mb = float("nan"), float("nan"), float("nan")
    if (y1 - y0) >= 11 and (x1 - x0) >= 11:
        try:
            pb, sb, mb = one(st[:, :, y0:y1, x0:x1], gt[:, :, y0:y1, x0:x1])
        except Exception:
            pass
    bb = b[0, 0].numpy()
    mae = float(np.abs(s01[bb] - g01[bb]).mean() * R)
    return pw, sw, mw, pb, sb, mb, mae


def evaluate_dir(vdir: pathlib.Path):
    items = []
    for f in sorted(vdir.glob("*_sct.npy")):
        name = f.name[: -len("_sct.npy")]
        s = np.load(f).astype(np.float64)
        g = np.load(vdir / f"{name}_gt.npy").astype(np.float64)
        m = (np.load(vdir / f"{name}_mask.npy") > 0).astype(np.float64)
        s01, g01 = to01(s), to01(g)
        acc = {k: [] for k in ("wp", "ws", "wm", "bp", "bs", "bm", "mae")}
        for z in range(g01.shape[0]):
            if m[z].sum() == 0:
                continue
            r = slice_metrics(s01[z], g01[z], m[z])
            for k, v in zip(acc, r):
                acc[k].append(v)
        anat = "BRAIN" if name.startswith("2B") else "PELVIS"
        items.append((name, anat, {k: float(np.nanmean(v)) for k, v in acc.items()}))
    return items


def fmt(v, nd=2):
    return "—" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    args = ap.parse_args()

    print("口径说明：whole = 全卷；body = 体轮廓外接矩形内的 PSNR/SSIM，MAE 为体内体素平均")
    for d in args.dirs:
        vdir = pathlib.Path(d) / "volumes"
        if not vdir.is_dir():
            print(f"\n[skip] 没有 volumes/: {d}")
            continue
        items = evaluate_dir(vdir)
        if not items:
            print(f"\n[skip] volumes 为空: {d}")
            continue
        print(f"\n{'='*104}\n{d}   （{len(items)} 例）\n{'='*104}")
        print(f"{'anatomy':8s} {'whole PSNR':>10s} {'whole SSIM':>10s} {'whole MS-SSIM':>13s} "
              f"{'body PSNR':>10s} {'body SSIM':>10s} {'body MS-SSIM':>13s} {'body MAE(HU)':>12s}")
        for anat in ("BRAIN", "PELVIS"):
            sub = [it[2] for it in items if it[1] == anat]
            if not sub:
                continue
            g = lambda k: float(np.nanmean([s[k] for s in sub]))
            print(f"{anat:8s} {fmt(g('wp')):>10s} {fmt(g('ws'),3):>10s} {fmt(g('wm'),3):>13s} "
                  f"{fmt(g('bp')):>10s} {fmt(g('bs'),3):>10s} {fmt(g('bm'),3):>13s} {fmt(g('mae'),1):>12s}")


if __name__ == "__main__":
    main()
