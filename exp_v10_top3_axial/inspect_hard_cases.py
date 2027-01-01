#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""inspect_hard_cases.py — Fast read-only autopsy of worst val/test cases to calibrate
MAP-Shift alignment confidence and 3D low-frequency scatter/cupping bias augmentation.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

HARD_CASES = ["2ABE175", "2ABA065", "2ABC214", "2ABB092", "2HNB050", "2THC105", "2ABC052", "2ABB047"]


def _sobel_mag(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def _local_ncc(a: torch.Tensor, b: torch.Tensor, mk: torch.Tensor, k: int = 7) -> float:
    pad = k // 2
    box = torch.ones(1, 1, k, k, dtype=torch.float32) / (k * k)
    ma = F.conv2d(a * mk, box, padding=pad)
    mb = F.conv2d(b * mk, box, padding=pad)
    mc = F.conv2d(mk, box, padding=pad).clamp(min=1e-4)
    ma, mb = ma / mc, mb / mc
    va = (F.conv2d(a * a * mk, box, padding=pad) / mc - ma * ma).clamp(min=1e-6)
    vb = (F.conv2d(b * b * mk, box, padding=pad) / mc - mb * mb).clamp(min=1e-6)
    cov = F.conv2d(a * b * mk, box, padding=pad) / mc - ma * mb
    ncc = (cov / torch.sqrt(va * vb)).clamp(-1.0, 1.0)
    valid = mk > 0.5
    return float(ncc[valid].mean().item()) if valid.any() else 0.0


def main() -> None:
    ndir = ROOT / "data_hr" / "native_elx_org"
    print(f"{'Subj':8s} {'Shape':16s} {'Spacing':18s} {'CB_mean':>8s} {'CT_mean':>8s} {'Bias':>7s} {'CB-CT_MAE':>10s} {'GradNCC':>8s} {'Pct_Misalign(<0.3)':>19s}")
    for s in HARD_CASES:
        anat = s[1:3]
        p = ndir / "train" / anat / f"{s}.npy"
        mp = ndir / "meta" / anat / f"{s}.json"
        if not p.is_file():
            continue
        arr = np.load(p)
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        cb, ct, mk = arr[0].astype(np.float32), arr[1].astype(np.float32), (arr[2] > 0.5)
        sp = meta.get("spacing", [1.0, 1.0, 3.0])
        cb_m, ct_m = float(cb[mk].mean()), float(ct[mk].mean())
        bias = cb_m - ct_m
        raw_mae = float(np.abs(cb[mk] - ct[mk]).mean())
        # Measure gradient NCC on mid 5 slices
        D = cb.shape[0]
        zs = np.linspace(D // 4, 3 * D // 4, min(5, D)).astype(int)
        nccs = []
        mis_fracs = []
        for z in zs:
            mz = mk[z]
            if mz.sum() < 100:
                continue
            a = _sobel_mag(torch.from_numpy(np.clip((cb[z] + 1024.0) / 4095.0, 0, 1))[None, None])
            b = _sobel_mag(torch.from_numpy(np.clip((ct[z] + 1024.0) / 4095.0, 0, 1))[None, None])
            m = torch.from_numpy(mz.astype(np.float32))[None, None]
            k = 7
            pad = k // 2
            box = torch.ones(1, 1, k, k, dtype=torch.float32) / (k * k)
            mc = F.conv2d(m, box, padding=pad).clamp(min=1e-4)
            ma = F.conv2d(a * m, box, padding=pad) / mc
            mb = F.conv2d(b * m, box, padding=pad) / mc
            va = (F.conv2d(a * a * m, box, padding=pad) / mc - ma * ma).clamp(min=1e-6)
            vb = (F.conv2d(b * b * m, box, padding=pad) / mc - mb * mb).clamp(min=1e-6)
            cov = F.conv2d(a * b * m, box, padding=pad) / mc - ma * mb
            ncc = (cov / torch.sqrt(va * vb)).clamp(-1.0, 1.0)[0, 0][mz]
            nccs.append(float(ncc.mean().item()))
            mis_fracs.append(float((ncc < 0.3).float().mean().item()))
        print(
            f"{s:8s} {str(list(cb.shape)):16s} {str([round(x,2) for x in sp]):18s} "
            f"{cb_m:8.1f} {ct_m:8.1f} {bias:+7.1f} {raw_mae:10.1f} "
            f"{np.mean(nccs):8.3f} {100*np.mean(mis_fracs):18.1f}%"
        )

    # Also compute dataset-wide bias stats across 60 random cases
    rng = np.random.default_rng(42)
    all_npys = sorted((ndir / "train").rglob("*.npy"))
    picks = rng.choice(len(all_npys), size=min(60, len(all_npys)), replace=False)
    biases = []
    maes = []
    for i in picks:
        a = np.load(all_npys[i], mmap_mode="r")
        mk = a[2] > 0.5
        cb, ct = np.asarray(a[0])[mk], np.asarray(a[1])[mk]
        biases.append(float(cb.mean() - ct.mean()))
        maes.append(float(np.abs(cb - ct).mean()))
    print(
        f"\nRandom 60-case native CBCT-CT stats: bias mean={np.mean(biases):+.1f} std={np.std(biases):.1f} "
        f"p05={np.percentile(biases,5):+.1f} p95={np.percentile(biases,95):+.1f} | "
        f"raw MAE mean={np.mean(maes):.1f} std={np.std(maes):.1f}"
    )


if __name__ == "__main__":
    main()
