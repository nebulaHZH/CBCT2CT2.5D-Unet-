#!/usr/bin/env python3
"""compare_encoder.py — 预训练编码器 vs 从零训 UNet 的同口径对照（逐例 + 图）。

只改一个变量：网络。数据、划分、归一化、滑窗、指标全部走 scripts/volume_infer.py。

用法：
    python scripts/compare_encoder.py ^
      --cache_dir ...\\cache256 --split_file splits/seed42_2025_AB.json --subset test ^
      --ckpt base=checkpoints/AB_v2aug/best.pt ^
      --ckpt enc34=checkpoints/AB_v2aug_enc34/best.pt ^
      --subjects 2ABA082 2ABE024 --out results/figures/enc34
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.enc_unet import build_net
from scripts.volume_infer import (  # noqa: E402
    HU_MAX, HU_MIN, HU_RANGE, body_metrics, load_cached_volume,
    normalize_volume, predict_volume,
)

TISSUES = [("air", -1100, -800), ("fat", -120, -50), ("soft", 10, 70), ("bone", 300, 2000)]


def tissue_mae(pred_hu, gt_hu, mk):
    out = {}
    b = mk > 0
    for name, lo, hi in TISSUES:
        sel = b & (gt_hu >= lo) & (gt_hu < hi)
        out[name] = float(np.abs(pred_hu[sel] - gt_hu[sel]).mean()) if sel.sum() > 500 else float("nan")
    out["all"] = float(np.abs(pred_hu[b] - gt_hu[b]).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--subset", default="test")
    ap.add_argument("--in_channels", type=int, default=5)
    ap.add_argument("--ckpt", action="append", required=True, help="name=path")
    ap.add_argument("--subjects", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.loads(pathlib.Path(a.split_file).read_text(encoding="utf-8"))
    wanted = split[a.subset] if a.subset != "all" else None
    root = pathlib.Path(a.cache_dir) / "train" / f"n{a.in_channels}"
    files = {f.stem: f for f in root.rglob("*.npy")}
    if wanted:
        todo = [s for s in wanted if s in files]
    else:
        todo = sorted(files)
    print(f"[compare] {len(todo)} subjects on {a.subset}")

    nets = []
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=dev, weights_only=False)
        net = build_net(ck.get("args", {}), in_channels=a.in_channels, device=dev)
        net.load_state_dict(ck["model_state_dict"])
        net.eval()
        nets.append((name, net))
        print(f"  {name}: step={ck.get('step')} valPSNR={ck.get('psnr_body')}")

    rows = {n: [] for n, _ in nets}
    tissue = {n: [] for n, _ in nets}
    cache = {}
    for i, s in enumerate(todo):
        raw = load_cached_volume(files[s])
        cb01, gt01, mk, ct_hu = normalize_volume(raw)
        cache[s] = (cb01, gt01, mk, ct_hu, raw["cbct"].float())
        for name, net in nets:
            pred = predict_volume(net, cb01, a.in_channels, dev, a.batch_size)
            m = body_metrics(pred, gt01, mk)
            rows[name].append({"subj": s, **m})
            pred_hu = np.where(mk.numpy() > 0, pred.numpy() * HU_RANGE + HU_MIN, HU_MIN)
            tissue[name].append(tissue_mae(pred_hu, ct_hu.numpy(), mk.numpy()))
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(todo)}", flush=True)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    print(f"\n{'model':10s} {'PSNR':>7s} {'MAE':>8s}   " + "  ".join(f"{t[0]:>6s}" for t in TISSUES))
    for name, _ in nets:
        r = rows[name]
        psnr = float(np.mean([x["psnr_body"] for x in r]))
        mae = float(np.mean([x["mae_body_hu"] for x in r]))
        tis = {t: float(np.nanmean([d[t] for d in tissue[name]])) for t, _, _ in TISSUES}
        tis["all"] = mae
        summary[name] = {"psnr_body": psnr, "mae_body_hu": mae, "per_tissue": tis,
                         "rows": r}
        print(f"{name:10s} {psnr:7.2f} {mae:8.1f}   " + "  ".join(f"{tis[t[0]]:6.1f}" for t in TISSUES))
    (out / "compare.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    # ---------------- 图 ----------------
    subs = a.subjects or todo[:2]
    for s in subs:
        if s not in cache:
            continue
        cb01, gt01, mk, ct_hu, cb_raw = cache[s]
        # 取体中面积最大的一层
        areas = (mk > 0).sum(dim=(1, 2)).numpy()
        z = int(np.argmax(areas))
        hu = lambda t: (t * HU_RANGE + HU_MIN).numpy()
        body = (mk[z] > 0).numpy()

        def masked(img):
            out = np.array(img, copy=True)
            out[~body] = HU_MIN
            return out

        cb_img = masked(cb_raw[z].numpy())        # 显示原始 CBCT，不用 CT 的窗重标定
        cbv = cb_img[body]
        cb_lo, cb_hi = ((float(np.percentile(cbv, 1)), float(np.percentile(cbv, 99)))
                        if cbv.size else (-200.0, 200.0))

        for name, net in nets:
            p = predict_volume(net, cb01, a.in_channels, dev, a.batch_size)
            cache[(s, name)] = masked(hu(p[z]))

        items = [("CBCT", cb_img, cb_lo, cb_hi)]
        items += [(n, cache[(s, n)], None, None) for n, _ in nets]
        items += [("GT", masked(hu(gt01[z])), None, None)]

        rows = ((-150, 250), (-50, 100))
        fig, axes = plt.subplots(2, len(items), figsize=(4.0 * len(items), 8.4))
        for j, (title, img, w0, w1) in enumerate(items):
            for r, (rlo, rhi) in enumerate(rows):
                lo_, hi_ = (w0, w1) if w0 is not None else (rlo, rhi)
                ax = axes[r, j]
                ax.imshow(np.clip(img, lo_, hi_), cmap="gray", vmin=lo_, vmax=hi_)
                ax.axis("off")
                if r == 0:
                    ax.set_title(f"{title}   [{lo_:.0f},{hi_:.0f}]", fontsize=10)
        fig.suptitle(f"{s}  z={z}", fontsize=12)
        fig.tight_layout()
        fig.savefig(out / f"{s}_compare.png", dpi=130)
        plt.close(fig)

        # 误差图
        fig, axes = plt.subplots(1, len(nets), figsize=(4.2 * len(nets), 4.6))
        if len(nets) == 1:
            axes = [axes]
        for j, (name, _) in enumerate(nets):
            err = np.abs(cache[(s, name)] - hu(gt01[z]))
            im = axes[j].imshow(err, cmap="magma", vmin=0, vmax=300)
            axes[j].set_title(f"|error| {name}", fontsize=11)
            axes[j].axis("off")
        fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="HU")
        fig.suptitle(f"{s} z={z} absolute error", fontsize=12)
        fig.savefig(out / f"{s}_error.png", dpi=130)
        plt.close(fig)

    # 汇总柱状图
    names = [n for n, _ in nets]
    tis_names = [t[0] for t in TISSUES] + ["all"]
    x = np.arange(len(tis_names))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for k, name in enumerate(names):
        vals = [summary[name]["per_tissue"][t] for t in tis_names]
        ax.bar(x + k * w - 0.4 + w / 2, vals, w, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(tis_names)
    ax.set_ylabel("MAE (HU)")
    ax.set_title(f"AB {a.subset}: MAE by tissue")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "mae_by_tissue.png", dpi=140)
    plt.close(fig)
    print(f"\n[done] figures -> {out}")


if __name__ == "__main__":
    main()
