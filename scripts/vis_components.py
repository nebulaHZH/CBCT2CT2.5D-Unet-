#!/usr/bin/env python3
"""vis_components.py — 可视化成分分解模型的四张组织分数图。

这是成分分解方法最有解释力的图：网络不是直接吐 HU，而是先预测
air/fat/soft/bone 四个成分分数，再由物理锚点合成 sCT。
图上应能看出：骨区 c_bone→1、肺区 c_air→1、脂肪层 c_fat 高。

用法：
    python scripts/vis_components.py --ckpt checkpoints/AB_comp/best.pt \
      --cache_dir .../cache256 --subject 2ABB061 --out results/figures/components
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

from models.compositional import CompositionalUNet  # noqa: E402
from scripts.volume_infer import (  # noqa: E402
    HU_MAX, HU_MIN, load_cached_volume, normalize_volume, predict_volume,
)

CLASS_NAMES = ["空气 / 肺", "脂肪", "软组织", "骨"]


def find_file(cache: pathlib.Path, subj: str) -> pathlib.Path:
    for d in sorted((cache / "train" / "n5").iterdir()):
        for ext in (".npy", ".pt"):
            p = d / f"{subj}{ext}"
            if p.is_file():
                return p
    raise FileNotFoundError(subj)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_slices", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cargs = ck.get("args", {})
    net = CompositionalUNet(in_channels=int(cargs.get("in_channels", 5)),
                            base_ch=int(cargs.get("base_ch", 64)),
                            num_res_units=int(cargs.get("num_res_units", 2))).to(dev)
    net.load_state_dict(ck["model_state_dict"]); net.eval()

    p = find_file(pathlib.Path(a.cache_dir), a.subject)
    cb, gt, mk, _ = normalize_volume(load_cached_volume(p))
    body = mk > 0

    # 逐层取成分图
    D = cb.shape[0]
    half = a.n_slices // 2
    idxs = [torch.clamp(torch.arange(z - half, z + half + 1), 0, D - 1) for z in range(D)]
    xs = torch.stack([cb[i] for i in idxs])
    probs = []
    with torch.no_grad():
        for b0 in range(0, D, a.batch):
            xb = xs[b0:b0 + a.batch].to(dev)
            _, _, c = net(xb, return_parts=True)
            probs.append(c.float().cpu())
    probs = torch.cat(probs)                      # (D,4,H,W)

    # 选出体内面积最大的层
    area = mk.reshape(D, -1).sum(1).numpy()
    z = int(np.argmax(area))

    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 7, figsize=(28, 4.6))
    axes[0].imshow(cb[z], cmap="gray", vmin=np.percentile(cb[z][body[z]], 1),
                   vmax=np.percentile(cb[z][body[z]], 99))
    axes[0].set_title("CBCT（输入）", fontsize=12)
    vmin, vmax = np.percentile(gt[z][body[z]], 1), np.percentile(gt[z][body[z]], 99)
    axes[1].imshow(gt[z], cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title("GT CT", fontsize=12)
    pred = predict_volume(net, cb, a.n_slices, dev, a.batch)
    axes[2].imshow(pred[z].numpy(), cmap="gray", vmin=vmin, vmax=vmax)
    axes[2].set_title("sCT（成分合成）", fontsize=12)
    for i in range(4):
        ax = axes[3 + i]
        # 背景未参与训练，成分图在体外无意义 → 显示时乘掩膜
        cm = probs[z, i].numpy() * (mk[z].numpy() > 0)
        ax.imshow(cm, cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"成分分数 c: {CLASS_NAMES[i]}", fontsize=11)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{a.subject}  z={z}   成分分解：sCT = Σ c_k·μ_k + 残差   "
                 f"（μ 初值 air/fat/soft/bone = −1000/−90/40/650 HU）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fp = out / f"{a.subject}_z{z:03d}_components.png"
    fig.savefig(fp, dpi=110); plt.close(fig)
    print(f"saved {fp}")

    mu_hu = [round(float(v) * (HU_MAX - HU_MIN) + HU_MIN) for v in net.mu.detach().cpu()]
    print("学到的锚点 μ (HU):", dict(zip(CLASS_NAMES, mu_hu)))


if __name__ == "__main__":
    main()
