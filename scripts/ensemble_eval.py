#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ensemble_eval.py — 多 checkpoint 集成 + TTA 的全卷推理与评估。

用法：
    python scripts/ensemble_eval.py --cache_dir ...\\cache256 ^
      --split_file splits\\seed42_2025_AB.json --subset test ^
      --models "f0=checkpoints\\AB_fold0\\best.pt" ^
               "f1=checkpoints\\AB_fold1\\best.pt" ^
      --tta_mode fliph --out eval_results/AB_ens_TEST26

输出与 eval_unet.py 相同（volumes/*.npy + metrics.csv/json），可直接喂给
scripts/eval_official_protocol.py 和 scripts/diagnose_error.py。

TTA 模式：
    none   不增强
    flip   翻转 W 轴（左右）
    fliph  翻转 H 轴（上下）—— 训练增广 RandFlipd(spatial_axis=1) 就是这条
    d4     4 旋转 × 2 翻转，共 8 个变体
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from models.enc_unet import build_net as _build_net_shared  # noqa: E402
from scripts.volume_infer import (  # noqa: E402
    HU_MIN,
    HU_MAX,
    HU_RANGE,
    aggregate,
    body_metrics,
    load_cached_volume,
    normalize_volume,
    predict_volume,
)


def build_net(ckpt: str, dev: torch.device, in_channels: int | None = None):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    cargs = ck.get("args", {})
    ch = int(in_channels or cargs.get("in_channels", 5))
    net = _build_net_shared(cargs, in_channels=ch, device=dev)
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    return net, ck.get("step")


# ---- TTA：每个 op = (旋转 90° 的次数 k, 翻转轴 axis)，axis=0 表示不翻转 ----
def d4_ops(mode: str):
    if mode == "none":
        return [(0, 0)]
    if mode == "flip":            # 翻转 W 轴（左右）
        return [(0, 0), (0, 2)]
    if mode == "fliph":           # 翻转 H 轴（上下）
        return [(0, 0), (0, 1)]
    return [(k, 0) for k in range(4)] + [(k, 2) for k in range(4)]      # D4


def tta_forward(x: torch.Tensor, k: int, axis: int) -> torch.Tensor:
    y = torch.rot90(x, k, dims=(-2, -1)) if k else x
    return y.flip(axis - 3) if axis else y          # axis 1/2 -> dims -2/-1


def tta_inverse(y: torch.Tensor, k: int, axis: int) -> torch.Tensor:
    if axis:
        y = y.flip(axis - 3)
    return torch.rot90(y, -k, dims=(-2, -1)) if k else y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--subset", default="test", choices=["test", "val", "all"])
    ap.add_argument("--spatial_size", type=int, default=256)
    ap.add_argument("--in_channels", type=int, default=5)
    ap.add_argument("--models", nargs="+", required=True, help="name=path 或 path")
    ap.add_argument("--tta", action="store_true", help="等价于 --tta_mode fliph")
    ap.add_argument("--tta_mode", default="none",
                    choices=["none", "flip", "fliph", "d4"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 例（冒烟测试用）")
    a = ap.parse_args()

    dev = torch.device(f"cuda:{a.device}" if torch.cuda.is_available() else "cpu")
    nets = []
    for spec in a.models:
        name, _, path = spec.partition("=")
        if not path:
            name, path = pathlib.Path(name).parent.name, name
        net, step = build_net(path, dev, a.in_channels)
        nets.append((name, net))
        print(f"[model] {name}: {path} (step={step})", flush=True)

    split = json.loads(pathlib.Path(a.split_file).read_text(encoding="utf-8"))
    root = pathlib.Path(a.cache_dir) / "train" / f"n{a.in_channels}"
    files_all = sorted(list(root.rglob("*.pt")) + list(root.rglob("*.npy")))
    if a.subset == "all":
        files = files_all
    else:
        wanted = set(split[a.subset])
        files = [f for f in files_all if f.stem in wanted]
    if a.limit > 0:
        files = files[: a.limit]
    tta_mode = "fliph" if (a.tta and a.tta_mode == "none") else a.tta_mode
    ops = d4_ops(tta_mode)
    print(f"[eval] {len(files)} 例, TTA={tta_mode} ({len(ops)} 变体/模型)", flush=True)

    out = pathlib.Path(a.out)
    vdir = out / "volumes"
    vdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, fp in enumerate(files):
        raw = load_cached_volume(fp)
        cb01, gt01, mk, ct_hu = normalize_volume(raw)
        acc = None
        for _, net in nets:
            for k, axis in ops:
                xin = tta_forward(cb01, k, axis).contiguous()
                p = tta_inverse(predict_volume(net, xin, a.in_channels, dev, a.batch_size), k, axis)
                acc = p if acc is None else acc + p
        pred = acc / (len(nets) * len(ops))
        m = body_metrics(pred, gt01, mk)
        sct = np.where(mk.numpy() > 0, pred.numpy().astype(np.float32) * HU_RANGE + HU_MIN, HU_MIN)
        gt = np.where(mk.numpy() > 0, ct_hu.numpy().astype(np.float32), HU_MIN)
        np.save(vdir / f"{fp.stem}_sct.npy", sct)
        np.save(vdir / f"{fp.stem}_gt.npy", gt)
        np.save(vdir / f"{fp.stem}_mask.npy", (mk.numpy() > 0).astype(np.float32))
        rows.append({"anatomy": fp.parent.name, "subj_id": fp.stem, **m})
        if (i + 1) % 5 == 0 or i + 1 == len(files):
            print(f"  {i+1}/{len(files)}  {fp.stem}  bodyPSNR={m['psnr_body']:.2f}  "
                  f"MAE={m['mae_body_hu']:.1f}", flush=True)

    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    agg = aggregate(rows)
    (out / "metrics.json").write_text(
        json.dumps({"aggregate": agg, "rows": rows,
                    "models": [n for n, _ in nets], "tta": tta_mode,
                    "split_file": a.split_file, "subset": a.subset},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ensemble {out.name}] n={len(rows)}")
    for anat, d in agg.items():
        print(f"  {anat:7s} n={int(d['n']):3d}  bodyPSNR={d['psnr_body']:.2f}  "
              f"bodyMAE={d['mae_body_hu']:.1f} HU")


if __name__ == "__main__":
    main()
