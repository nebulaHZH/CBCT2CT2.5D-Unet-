#!/usr/bin/env python3
"""vis_compare_models.py — 扩散(128) vs U-Net(256) vs GT 的目视对比。

注意：扩散输出是 128x128，U-Net 是 256x256。图上会把扩散版**上采样到 256**
并标注，避免被误认为同分辨率比较。

用法：
    .venv\\Scripts\\python.exe -m scripts.vis_compare_models \
      --unet eval_results/FULL72_Unet256 --diff eval_results/FULL72_D \
      --data_root D:/0_docs/huhengzhang/code/dataset/Task2 \
      --subjects 2BA049 2PC060 --out eval_results/vis_models
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

HU_MIN, HU_MAX = -1024.0, 3071.0
R = HU_MAX - HU_MIN


def load(d, subj, key):
    return np.load(pathlib.Path(d) / "volumes" / f"{subj}_{key}.npy").astype(np.float64)


def up(x, s):
    t = torch.from_numpy(x)[None, None]
    return F.interpolate(t, size=(s, s), mode="nearest")[0, 0].numpy()


def cbct_panel(subj, data_root, z, S):
    import SimpleITK as sitk
    anat = "brain" if subj.startswith("2B") else "pelvis"
    p = pathlib.Path(data_root) / anat / subj / "cbct.nii.gz"
    v = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(str(p))).astype(np.float32))
    v = F.interpolate(v.unsqueeze(1), size=(S, S), mode="bilinear", align_corners=False)[:, 0].numpy()
    z2 = int(round(z / max(1, v.shape[0] - 1) * (v.shape[0] - 1)))
    return v[min(z2, v.shape[0] - 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", required=True)
    ap.add_argument("--diff", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--subjects", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slice_fracs", nargs="+", type=float, default=[0.5])
    args = ap.parse_args()

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)

    for subj in args.subjects:
        su = load(args.unet, subj, "sct"); gu = load(args.unet, subj, "gt")
        mu = load(args.unet, subj, "mask")
        sd = load(args.diff, subj, "sct")
        md = load(args.diff, subj, "mask")
        S = su.shape[-1]
        D = su.shape[0]
        Dd = sd.shape[0]
        for frac in args.slice_fracs:
            z = int((D - 1) * frac)
            zd = int((Dd - 1) * frac)
            mk = mu[z] > 0
            cb = cbct_panel(subj, args.data_root, z, S)
            U = np.where(mk, su[z], HU_MIN)
            Dd_img = up(np.where(md[min(zd, Dd - 1)] > 0, sd[min(zd, Dd - 1)], HU_MIN), S)
            G = np.where(mk, gu[z], HU_MIN)

            def psnr(a):
                b = mk
                a01 = (np.clip(a, HU_MIN, HU_MAX) - HU_MIN) / R
                g01 = (np.clip(G, HU_MIN, HU_MAX) - HU_MIN) / R
                return 10 * np.log10(1.0 / max(float(((a01[b] - g01[b]) ** 2).mean()), 1e-12))

            fig, ax = plt.subplots(2, 4, figsize=(19, 9.4))
            names = ["CBCT（输入）",
                     f"扩散 128\nPSNR {psnr(Dd_img):.2f} dB",
                     f"U-Net 256\nPSNR {psnr(U):.2f} dB", "GT CT"]
            imgs = [cb, Dd_img, U, G]
            for r, (lo, hi) in enumerate([(-150, 250), (-50, 100)]):
                for c in range(4):
                    a = ax[r, c]
                    if c == 0:
                        a.imshow(imgs[c], cmap="gray", interpolation="bilinear")
                    else:
                        a.imshow(imgs[c], cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
                    if r == 0:
                        a.set_title(names[c], fontsize=12)
                    if r == 1:
                        a.set_title(f"窗 [{lo},{hi}] HU", fontsize=10)
                    a.axis("off")
            fig.suptitle(f"{subj}  z={z}   扩散版由 128×128 上采样显示（非同分辨率对照）",
                         fontsize=12)
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            p = out / f"{subj}_z{z:03d}_diff_vs_unet.png"
            fig.savefig(p, dpi=105); plt.close(fig)
            print(f"{subj} z={z:3d}  diff {psnr(Dd_img):6.2f}  unet {psnr(U):6.2f}  -> {p.name}")


if __name__ == "__main__":
    main()
