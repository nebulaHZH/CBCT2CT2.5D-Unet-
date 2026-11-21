#!/usr/bin/env python3
"""make_figures.py — 生成论文用的 CBCT / sCT / GT / 误差图 对比图。

数据来源：
    {eval_dir}/volumes/{subj}_{sct,gt,mask}.npy   （scripts/eval_unet.py 产出，HU）
    {cache_dir}/train/n5/{BRAIN,PELVIS}/{subj}.pt （取 CBCT 原图做输入列）

输出：每例一张 PNG，2 行 × 4 列
    行 1：标准窗 [-150, 250] HU
    行 2：软组织窗 [-50, 100] HU
    列：CBCT(输入) | sCT(预测) | GT CT | |sCT-GT| 误差图

用法：
    python scripts/make_figures.py \
      --eval_dir eval_results/FIXED_UNet256_TEST36 \
      --cache_dir ../CBCT2CT_2.5D/data/real_cache256 \
      --subjects 2BA049 2BC002 2PA011 2PC016 \
      --out results/figures/best_unet256
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.volume_infer import HU_MAX, HU_MIN, load_cached_volume  # noqa: E402

WINDOWS = [(-150.0, 250.0), (-50.0, 100.0)]


def load_npy(d: pathlib.Path, subj: str, key: str) -> np.ndarray:
    return np.load(d / "volumes" / f"{subj}_{key}.npy").astype(np.float64)


def find_cbct(cache_dir: pathlib.Path, subj: str) -> np.ndarray:
    """支持 .npy（memmap）与 .pt 两种缓存；解剖目录动态查找（BRAIN/PELVIS 或 HN/TH/AB）。"""
    root = cache_dir / "train" / "n5"
    for anat_dir in sorted([d for d in root.iterdir() if d.is_dir()]):
        for ext in (".npy", ".pt"):
            p = anat_dir / f"{subj}{ext}"
            if p.is_file():
                return load_cached_volume(p)["cbct"].float().numpy().astype(np.float64)
    raise FileNotFoundError(f"{subj} 不在缓存里: {cache_dir}")


def pick_slices(mask: np.ndarray, n: int = 2) -> list[int]:
    """在"体内面积足够大"的层里取 2 层，避开首尾的细碎切面。"""
    area = mask.reshape(mask.shape[0], -1).sum(1)
    valid = np.where(area > 0)[0]
    if len(valid) == 0:
        return [mask.shape[0] // 2]
    good = np.where(area >= 0.6 * area.max())[0]
    if len(good) < 2:
        good = valid
    z1 = int(good[int(0.50 * (len(good) - 1))])
    z2 = int(good[int(0.15 * (len(good) - 1))])
    out = [z1]
    if n > 1 and abs(z2 - z1) > 8:
        out.append(z2)
    return out


def body_metrics(sct: np.ndarray, gt: np.ndarray, mk: np.ndarray) -> tuple[float, float]:
    b = mk > 0
    s01 = (np.clip(sct, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
    g01 = (np.clip(gt, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
    mse = max(float(((s01[b] - g01[b]) ** 2).mean()), 1e-12)
    return 10.0 * np.log10(1.0 / mse), float(np.abs(sct[b] - gt[b]).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--subjects", nargs="+", default=None)
    ap.add_argument("--auto_pick", type=int, default=0,
                    help=">0 时忽略 --subjects：按每个解剖体内 PSNR 的中位数挑 N 例")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=110)
    a = ap.parse_args()

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ed = pathlib.Path(a.eval_dir)
    cache = pathlib.Path(a.cache_dir)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    subjects = a.subjects
    if a.auto_pick > 0:
        subjects = []
        for anat, is_brain in (("BRAIN", True), ("PELVIS", False)):
            cands: list[tuple[float, str]] = []
            for f in (ed / "volumes").glob("*_sct.npy"):
                subj = f.name[: -len("_sct.npy")]
                if subj.startswith("2B") != is_brain:
                    continue
                s, g, m = (load_npy(ed, subj, k) for k in ("sct", "gt", "mask"))
                psnr, _ = body_metrics(s, g, m)
                cands.append((psnr, subj))
            if not cands:
                continue
            cands.sort()
            med = cands[(len(cands) - 1) // 2][0]
            cands.sort(key=lambda t: abs(t[0] - med))
            subjects += [s for _, s in cands[: a.auto_pick]]
        print(f"[auto_pick] {subjects}")

    for subj in subjects:
        sct = load_npy(ed, subj, "sct")
        gt = load_npy(ed, subj, "gt")
        mk = load_npy(ed, subj, "mask")
        cb = find_cbct(cache, subj)
        if cb.shape != gt.shape:
            t = torch.from_numpy(cb)[:, None]
            cb = torch.nn.functional.interpolate(
                t, size=gt.shape[-2:], mode="bilinear", align_corners=False)[:, 0].numpy()

        for z in pick_slices(mk):
            m = mk[z] > 0
            if m.sum() == 0:
                continue
            psnr, mae = body_metrics(sct[z], gt[z], mk[z])
            cb_z = cb[z]
            cb_lo, cb_hi = np.percentile(cb_z[m], [1, 99])
            err = np.where(m, np.abs(sct[z] - gt[z]), np.nan)

            fig, axes = plt.subplots(2, 4, figsize=(18, 9))
            for r, (lo, hi) in enumerate(WINDOWS):
                axes[r, 0].imshow(cb_z, cmap="gray", vmin=cb_lo, vmax=cb_hi)
                axes[r, 1].imshow(sct[z], cmap="gray", vmin=lo, vmax=hi)
                axes[r, 2].imshow(gt[z], cmap="gray", vmin=lo, vmax=hi)
                im = axes[r, 3].imshow(err, cmap="inferno", vmin=0, vmax=150)
                for c in range(4):
                    axes[r, c].axis("off")
                axes[r, 0].set_title(f"CBCT（输入）\n窗 [{lo:.0f},{hi:.0f}] HU", fontsize=11)
                axes[r, 1].set_title("sCT（UNet）", fontsize=11)
                axes[r, 2].set_title("GT CT", fontsize=11)
                axes[r, 3].set_title("|sCT − GT| (HU)", fontsize=11)
            cb_colorbar = fig.colorbar(im, ax=axes[:, 3], fraction=0.025, pad=0.01)
            cb_colorbar.set_label("HU", fontsize=9)
            fig.suptitle(f"{subj}　z={z}　体内 PSNR {psnr:.2f} dB　MAE {mae:.1f} HU",
                         fontsize=13)
            fig.tight_layout(rect=[0, 0, 0.97, 0.96])
            p = out / f"{subj}_z{z:03d}_cbct_sct_gt.png"
            fig.savefig(p, dpi=a.dpi)
            plt.close(fig)
            print(f"{subj} z={z:3d}  PSNR={psnr:.2f}  MAE={mae:.1f}  -> {p.name}")


if __name__ == "__main__":
    main()
