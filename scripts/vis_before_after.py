#!/usr/bin/env python3
"""vis_before_after.py — 同一病例、同一层，对比"修复前 / 修复后"两个模型。

用途：把"gamma 增广破坏 HU 映射"这个问题可视化 —— 同一张 CBCT、同一个模型结构，
只有增广不同，输出差异一目了然。比表格数字更有说服力。

用法：
    python scripts/vis_before_after.py \
      --before eval_results/SR2025_TH_small_TEST26 \
      --after  eval_results/SR2025_TH_v2aug_TEST26 \
      --cache_dir .../cache256 --subject 2THB035 \
      --labels "修复前(gamma 增广)" "修复后(v2 增广)" \
      --out results/figures/before_after.png
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scripts.volume_infer import load_cached_volume  # noqa: E402


def load(d: pathlib.Path, subj: str, key: str) -> np.ndarray:
    return np.load(d / "volumes" / f"{subj}_{key}.npy").astype(np.float64)


def find_cbct(cache: pathlib.Path, subj: str) -> np.ndarray:
    for d in sorted((cache / "train" / "n5").iterdir()):
        for ext in (".npy", ".pt"):
            p = d / f"{subj}{ext}"
            if p.is_file():
                return load_cached_volume(p)["cbct"].float().numpy().astype(np.float64)
    raise FileNotFoundError(subj)


def psnr_mae(pred, gt, mk):
    b = mk > 0
    mse = float(((pred[b] - gt[b]) ** 2).mean())
    p = 10 * np.log10(1.0 / max(mse / (4095.0 ** 2), 1e-12))
    return p, float(np.abs(pred[b] - gt[b]).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--labels", nargs=2, default=["修复前", "修复后"])
    ap.add_argument("--z", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    before = pathlib.Path(a.before); after = pathlib.Path(a.after)
    gt = load(before, a.subject, "gt"); mk = load(before, a.subject, "mask")
    s_b = load(before, a.subject, "sct"); s_a = load(after, a.subject, "sct")
    cb = find_cbct(pathlib.Path(a.cache_dir), a.subject)
    D = gt.shape[0]
    z = a.z if a.z is not None else int(np.argmax(mk.reshape(D, -1).sum(1)))
    body = mk[z] > 0
    lo, hi = -150, 250

    p_b, m_b = psnr_mae(s_b[z], gt[z], mk[z])
    p_a, m_a = psnr_mae(s_a[z], gt[z], mk[z])

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.1))
    cb_lo, cb_hi = np.percentile(cb[z][body], [1, 99])
    panels = [
        (cb[z], "CBCT（输入）", dict(vmin=cb_lo, vmax=cb_hi)),
        (s_b[z], f"{a.labels[0]}\nPSNR {p_b:.2f} dB / MAE {m_b:.0f} HU", dict(vmin=lo, vmax=hi)),
        (s_a[z], f"{a.labels[1]}\nPSNR {p_a:.2f} dB / MAE {m_a:.0f} HU", dict(vmin=lo, vmax=hi)),
        (gt[z], "GT CT", dict(vmin=lo, vmax=hi)),
    ]
    for ax, (img, title, kw) in zip(axes, panels):
        ax.imshow(img, cmap="gray", **kw)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.suptitle(f"{a.subject}  z={z}   同一病例、同一模型结构，仅增广不同（窗 [{lo},{hi}] HU）",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"saved {out}")
    print(f"  {a.labels[0]}: PSNR {p_b:.2f} dB / MAE {m_b:.0f} HU")
    print(f"  {a.labels[1]}: PSNR {p_a:.2f} dB / MAE {m_a:.0f} HU")


if __name__ == "__main__":
    main()
