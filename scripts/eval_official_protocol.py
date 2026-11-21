#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SynthRAD2025 official image-similarity protocol applied to local runs.

Port of SynthRAD2025/evaluation/image_metrics.py (MIT), replacing skimage calls
(peak_signal_noise_ratio / crop) with exact numpy equivalents, so the numbers are
on the same protocol as the challenge leaderboard / report:

  * evaluation inside the body-contour mask B (outside -> -1024 HU)
  * MAE (HU) inside B
  * PSNR with fixed dynamic range [-1024, 3071] HU (4095), inside B
  * MS-SSIM: 3D, 5 scales, 7x7x7 uniform window, masked mean per level

Two grids can be evaluated:
  --mode grid    : the 256x256 in-plane grid the model was trained/evaluated on
  --mode native  : the native 1x1x3 mm grid (prediction bilinearly upsampled),
                   i.e. what the challenge docker would actually score.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter
from scipy.signal import fftconvolve

DR_MIN, DR_MAX = -1024.0, 3071.0
DR = DR_MAX - DR_MIN
MS_WEIGHTS = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
MS_LUM = np.array([0, 0, 0, 0, 0.1333])


def _crop(a, pad):
    if pad <= 0:
        return a
    return a[pad:-pad, pad:-pad, pad:-pad]


def _ssim_at_scale(im1, im2, data_range, lum_w=1.0, con_w=1.0, str_w=1.0,
                   win_size=7, full=False):
    K1, K2 = 0.01, 0.03
    NP = win_size ** im1.ndim
    cov_norm = NP / (NP - 1)
    ux = uniform_filter(im1, size=win_size)
    uy = uniform_filter(im2, size=win_size)
    uxx = uniform_filter(im1 * im1, size=win_size)
    uyy = uniform_filter(im2 * im2, size=win_size)
    uxy = uniform_filter(im1 * im2, size=win_size)
    vx = np.clip(cov_norm * (uxx - ux * ux), 0, None)
    vy = np.clip(cov_norm * (uyy - uy * uy), 0, None)
    vxy = cov_norm * (uxy - ux * uy)
    vxsqrt, vysqrt = vx ** 0.5, vy ** 0.5
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2
    C3 = C2 / 2
    L = np.clip((2 * ux * uy + C1) / (ux * ux + uy * uy + C1), 0, None)
    C = np.clip((2 * vxsqrt * vysqrt + C2) / (vx + vy + C2), 0, None)
    S = np.clip((vxy + C3) / (vxsqrt * vysqrt + C3), 0, None)
    res = (L ** lum_w) * (C ** con_w) * (S ** str_w)
    pad = (win_size - 1) // 2
    m = _crop(res, pad).mean(dtype=np.float64)
    return (m, res) if full else m


def ms_ssim(gt, pred, mask):
    gt = np.clip(gt, DR_MIN, DR_MAX).astype(np.float32)
    pred = np.clip(pred, DR_MIN, DR_MAX).astype(np.float32)
    mask = np.where(mask > 0, 1.0, 0.0).astype(np.float32)
    gt = np.where(mask == 0, DR_MIN, gt)
    pred = np.where(mask == 0, DR_MIN, pred)
    gt = gt - DR_MIN
    pred = pred - DR_MIN

    target = 97
    padv = [(max((target - d) // 2, 0), max(target - d - (target - d) // 2, 0))
            for d in gt.shape]
    gt = np.pad(gt, padv, mode='edge')
    pred = np.pad(pred, padv, mode='edge')
    mask = np.pad(mask, padv, mode='edge')

    down = np.ones((2, 2, 2), np.float32) / 8.0
    vals = []
    for level in range(len(MS_WEIGHTS)):
        _, smap = _ssim_at_scale(gt, pred, DR, lum_w=MS_LUM[level],
                                 con_w=MS_WEIGHTS[level],
                                 str_w=MS_WEIGHTS[level], full=True)
        pad = 3
        vals.append(_crop(smap, pad)[_crop(mask, pad).astype(bool)].mean(dtype=np.float64))
        gt, pred = (fftconvolve(im, down, mode='same') for im in (gt, pred))
        gt, pred, mask = gt[::2, ::2, ::2], pred[::2, ::2, ::2], mask[::2, ::2, ::2]
    return float(np.prod([np.clip(v, 0, 1) for v in vals]))


def score(gt, pred, mask):
    mask = np.where(mask > 0, 1.0, 0.0).astype(np.float32)
    g = np.clip(np.where(mask == 0, DR_MIN, gt), DR_MIN, DR_MAX).astype(np.float64)
    p = np.clip(np.where(mask == 0, DR_MIN, pred), DR_MIN, DR_MAX).astype(np.float64)
    b = mask > 0
    diff = g[b] - p[b]
    mae = float(np.abs(diff).mean())
    mse = float((diff ** 2).mean())
    psnr = float(10.0 * np.log10(DR * DR / mse))
    ms = ms_ssim(gt, pred, mask)
    return {"mae": mae, "psnr": psnr, "ms_ssim": ms, "n_vox": int(b.sum())}


def read_mha(p):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(p))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["grid", "native"], default="native")
    ap.add_argument("--anat", nargs="+", default=["AB", "HN", "TH"])
    ap.add_argument("--runs", default="eval_results")
    ap.add_argument("--pattern", default="SR2025_{anat}_comp_TEST26",
                    help="评估目录名模板，如 SR2025_{anat}_dino_w01_TEST26")
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]   # 项目根目录
    proj = root
    data = root.parent / "dataset" / "SynthRAD2025_Task2"
    cache = data / "cache256" / "train" / "n5"
    native_root = data / "extracted" / "synthRAD2025_Task2_Train" / "Task2"

    rows = []
    t0 = time.time()
    for anat in a.anat:
        vdir = proj / a.runs / a.pattern.format(anat=anat) / "volumes"
        files = sorted(vdir.glob("*_sct.npy"))
        if a.subjects:
            files = [f for f in files if f.name[: -len("_sct.npy")] in set(a.subjects)]
        for i, f in enumerate(files):
            subj = f.name[: -len("_sct.npy")]
            sct = np.load(f).astype(np.float32)          # (D, 256, 256), HU
            if a.mode == "grid":
                arr = np.load(cache / anat / f"{subj}.npy", mmap_mode="r")
                gt = np.array(arr[1], dtype=np.float32)
                mk = np.array(arr[2], dtype=np.float32)
            else:
                gt = read_mha(native_root / anat / subj / "ct.mha")
                mk = read_mha(native_root / anat / subj / "mask.mha")
                if gt.shape[1:] != sct.shape[1:]:
                    t = torch.from_numpy(sct)[None]
                    t = F.interpolate(t, size=tuple(gt.shape[1:]), mode="bilinear",
                                      align_corners=False)
                    sct = t[0].numpy()
                assert gt.shape == sct.shape, (gt.shape, sct.shape, subj)
            r = score(gt, sct, mk)
            rows.append({"anatomy": anat, "subj": subj, **r})
            print(f"  [{anat} {i+1}/{len(files)}] {subj}  MAE={r['mae']:.1f}  "
                  f"PSNR={r['psnr']:.2f}  MS-SSIM={r['ms_ssim']:.4f}  "
                  f"({time.time()-t0:.1f}s)", flush=True)

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"mode": a.mode, "rows": rows}, indent=1), encoding="utf-8")

    print(f"\n=== {a.mode} ===")
    for anat in a.anat:
        sub = [r for r in rows if r["anatomy"] == anat]
        if not sub:
            continue
        m = lambda k: float(np.mean([r[k] for r in sub]))
        s = lambda k: float(np.std([r[k] for r in sub]))
        print(f"{anat:3s} n={len(sub):2d}  MAE={m('mae'):6.1f}±{s('mae'):4.1f}  "
              f"PSNR={m('psnr'):5.2f}±{s('psnr'):4.2f}  MS-SSIM={m('ms_ssim'):.4f}±{s('ms_ssim'):.4f}")
    m = lambda k: float(np.mean([r[k] for r in rows]))
    s = lambda k: float(np.std([r[k] for r in rows]))
    print(f"ALL n={len(rows):2d}  MAE={m('mae'):6.1f}±{s('mae'):4.1f}  "
          f"PSNR={m('psnr'):5.2f}±{s('psnr'):4.2f}  MS-SSIM={m('ms_ssim'):.4f}±{s('ms_ssim'):.4f}")


if __name__ == "__main__":
    main()
