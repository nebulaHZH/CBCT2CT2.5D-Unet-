#!/usr/bin/env python3
"""volume_infer.py — 全卷推理与指标的**单一实现**。

背景：旧代码里训练内验证只取每例中间窗（`random_window=False` 取 K//2），
而最终报告遍历全部层。两个口径不一致 → 选出来的 best.pt 不是"全卷最好"的。
更糟的是归一化逻辑在 train_unet.py / eval_unet.py 里各写了一遍，容易漂移
（历史上就出过 MAE 1.8e6 HU 的事故）。

本模块把「加载 → 归一化 → 滑窗 → 前向 → 指标」收敛到一处，训练内验证
和最终评估都调用它，保证口径一致。

缓存约定（与 data/prepare_real_cache.py 一致）：
    {cache}/train/n{K}/{BRAIN,PELVIS}/{subj}.pt
    = {"cbct": (D,H,W), "ct": (D,H,W), "mask": (D,H,W)}  # 原始 HU
"""
from __future__ import annotations

import pathlib
from typing import Iterable

import numpy as np
import torch

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN


def load_cached_volume(path: str | pathlib.Path) -> dict[str, torch.Tensor]:
    """读缓存，返回 (D,H,W) 的原始 HU 张量。

    支持两种缓存：.pt（整卷 pickle）与 .npy（(3,D,H,W) memmap）。
    只支持全卷缓存；多窗缓存 (K,5,H,W) 无法还原平滑的全卷推理，直接报错，
    避免静默产出错误指标。
    """
    p = str(path)
    if p.endswith(".npy"):
        arr = np.load(p, mmap_mode="r")
        return {
            "cbct": torch.from_numpy(np.array(arr[0])),
            "ct": torch.from_numpy(np.array(arr[1])),
            "mask": torch.from_numpy(np.array(arr[2])),
        }
    raw = torch.load(p, map_location="cpu", weights_only=False, mmap=False)
    if raw["mask"].ndim == 4:
        raise ValueError(
            f"{path} 是多窗缓存 (K,5,H,W)，本模块需要全卷缓存 (D,H,W)。"
            "请使用 real_cache256 / real_cache128vol 这类全卷 cache。"
        )
    return raw


def normalize_volume(raw: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """复现 CachedVolDataset 的归一化与掩膜处理。

    Returns:
        cb01   (D,H,W)  CBCT，逐体积 min-max 到 [0,1]，已乘掩膜
        gt01   (D,H,W)  CT，固定窗 [-1024,3071] 归一化，已乘掩膜
        mk     (D,H,W)  0/1 掩膜
        ct_hu  (D,H,W)  原始 HU 的 CT（用于 HU 指标）
    """
    cb = raw["cbct"].float()
    ct_hu = raw["ct"].float()
    mk = raw["mask"].float()

    lo, hi = float(cb.min()), float(cb.max())
    cb01 = (cb - lo) / max(hi - lo, 1e-6)
    cb01 = cb01 * mk

    gt01 = ((ct_hu.clamp(HU_MIN, HU_MAX) - HU_MIN) / HU_RANGE) * mk
    return cb01, gt01, mk, ct_hu


def make_windows(vol: torch.Tensor, n_slices: int) -> torch.Tensor:
    """(D,H,W) -> (D,n_slices,H,W)，每层取以其为中心的窗，边界 clamp。"""
    D = vol.shape[0]
    half = n_slices // 2
    idxs = [torch.clamp(torch.arange(z - half, z + half + 1), 0, D - 1) for z in range(D)]
    return torch.stack([vol[i] for i in idxs])


@torch.no_grad()
def predict_volume(
    net: torch.nn.Module,
    cb01: torch.Tensor,
    n_slices: int,
    device: torch.device,
    batch_size: int = 8,
) -> torch.Tensor:
    """对整卷逐层滑窗前向，返回 (D,H,W) 的 [0,1] 预测。"""
    xs = make_windows(cb01, n_slices)  # (D,n,H,W)
    out = []
    was_training = net.training
    net.eval()
    for b0 in range(0, xs.shape[0], batch_size):
        xb = xs[b0:b0 + batch_size].to(device)
        out.append(torch.clamp(net(xb), 0.0, 1.0).float().cpu())
    if was_training:
        net.train()
    return torch.cat(out)[:, 0]  # (D,H,W)


def body_metrics(pred01: torch.Tensor, gt01: torch.Tensor, mk: torch.Tensor) -> dict[str, float]:
    """体内指标：归一化域的 PSNR、HU 域的 MAE。"""
    b = mk > 0
    n = int(b.sum())
    if n == 0:
        return {"psnr_body": float("nan"), "mae_body_hu": float("nan"), "n_vox": 0}
    diff = pred01[b] - gt01[b]
    mse = float((diff ** 2).mean().clamp(min=1e-12))
    return {
        "psnr_body": float(10.0 * torch.log10(torch.tensor(1.0 / mse))),
        "mae_body_hu": float(diff.abs().mean() * HU_RANGE),
        "n_vox": n,
    }


@torch.no_grad()
def evaluate_subjects(
    net: torch.nn.Module,
    files: Iterable[pathlib.Path],
    n_slices: int,
    device: torch.device,
    batch_size: int = 8,
    verbose: bool = False,
) -> list[dict]:
    """对一组受试者做全卷推理并返回逐例指标。"""
    rows: list[dict] = []
    files = list(files)
    for i, f in enumerate(files):
        raw = load_cached_volume(f)
        cb01, gt01, mk, _ = normalize_volume(raw)
        pred = predict_volume(net, cb01, n_slices, device, batch_size)
        m = body_metrics(pred, gt01, mk)
        rows.append({
            "subj": f.stem,
            "anatomy": f.parent.name,
            **m,
        })
        if verbose:
            print(f"  [{i+1}/{len(files)}] {f.parent.name}/{f.stem}  "
                  f"bodyPSNR={m['psnr_body']:.2f}  MAE={m['mae_body_hu']:.1f}", flush=True)
    return rows


def aggregate(rows: list[dict]) -> dict[str, dict[str, float]]:
    """按解剖汇总指标（均值），并给出 ALL。

    解剖名从数据里动态取，以兼容 BRAIN/PELVIS（SynthRAD2023）
    与 HN/TH/AB（SynthRAD2025）。
    """
    anats = sorted({r["anatomy"] for r in rows})
    out: dict[str, dict[str, float]] = {}
    for anat in anats + ["ALL"]:
        sub = rows if anat == "ALL" else [r for r in rows if r["anatomy"] == anat]
        if not sub:
            continue
        out[anat] = {
            "n": float(len(sub)),
            "psnr_body": float(np.mean([r["psnr_body"] for r in sub])),
            "mae_body_hu": float(np.mean([r["mae_body_hu"] for r in sub])),
        }
    return out
