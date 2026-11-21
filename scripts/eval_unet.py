#!/usr/bin/env python3
"""eval_unet.py — 在固定划分的 val / test 子集上做全卷推理，产出可比体积与指标。

与 train_unet.py 共用 scripts/volume_infer.py（归一化 / 滑窗 / 指标只有一份实现），
并且只评估 splits/*.json 里指定的受试者，避免"用测试集选模型"。

输出：
    {out}/volumes/{subj}_sct.npy | _gt.npy | _mask.npy   # 供 formal_metrics.py
    {out}/metrics.csv                                    # 逐例
    {out}/metrics.json                                   # 汇总

用法：
    python scripts/eval_unet.py --cache_dir .../real_cache128vol --spatial_size 128 \
      --ckpt checkpoints/unet128_fixed/best.pt \
      --split_file splits/seed42_288_36_36.json --subset test \
      --out eval_results/FIXED_UNet128_TEST36
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
import torch

from monai.networks.nets import UNet

# 允许 `python scripts/eval_unet.py` 直接运行（此时 sys.path[0] 是 scripts/）
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.volume_infer import (  # noqa: E402
    HU_MAX,
    HU_MIN,
    HU_RANGE,
    aggregate,
    body_metrics,
    load_cached_volume,
    normalize_volume,
    predict_volume,
)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split_file", default="splits/seed42_288_36_36.json")
    p.add_argument("--subset", choices=["test", "val", "all"], default="test")
    p.add_argument("--spatial_size", type=int, default=128)
    p.add_argument("--in_channels", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--only_anatomy", type=str, default="",
                   help="只评估某个部位（如 AB），用于预计算级联一阶段体积")
    return p.parse_args()


def main() -> None:
    a = get_args()
    dev = torch.device(f"cuda:{a.device}" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cargs = ck.get("args", {})
    n_in = int(cargs.get("in_channels", a.in_channels))
    from models.enc_unet import build_net
    net = build_net(cargs, in_channels=n_in, device=dev)
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    print(f"[unet] ckpt step={ck.get('step')}  val_body_psnr={ck.get('psnr_body')}  "
          f"spatial={a.spatial_size}")

    split = json.loads(pathlib.Path(a.split_file).read_text(encoding="utf-8"))
    root = pathlib.Path(a.cache_dir) / "train" / f"n{a.in_channels}"
    # 支持 .pt 与 .npy（memmap）两种缓存
    files_all = sorted(list(root.rglob("*.pt")) + list(root.rglob("*.npy")))
    if getattr(a, "only_anatomy", ""):
        files_all = [f for f in files_all if f.parent.name == a.only_anatomy]
    if not files_all:
        raise RuntimeError(f"缓存目录里没有 *.pt / *.npy: {root}")

    if a.subset == "all":
        wanted = None
        files = files_all
    else:
        wanted = set(split[a.subset])
        files = [f for f in files_all if f.stem in wanted]
        missing = wanted - {f.stem for f in files}
        if missing:
            raise RuntimeError(f"{len(missing)} 个受试者不在缓存里: {sorted(missing)[:5]}")
    print(f"[eval] subset={a.subset}  {len(files)} 例")

    out = pathlib.Path(a.out)
    vdir = out / "volumes"
    vdir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for i, f in enumerate(files):
        raw = load_cached_volume(f)
        cb01, gt01, mk, ct_hu = normalize_volume(raw)
        pred = predict_volume(net, cb01, a.in_channels, dev, a.batch_size)
        m = body_metrics(pred, gt01, mk)

        sct = np.where(mk.numpy() > 0, pred.numpy().astype(np.float32) * HU_RANGE + HU_MIN, HU_MIN)
        gt = np.where(mk.numpy() > 0, ct_hu.numpy().astype(np.float32), HU_MIN)
        mkn = (mk.numpy() > 0).astype(np.float32)
        np.save(vdir / f"{f.stem}_sct.npy", sct)
        np.save(vdir / f"{f.stem}_gt.npy", gt)
        np.save(vdir / f"{f.stem}_mask.npy", mkn)

        rows.append({"anatomy": f.parent.name, "subj_id": f.stem, **m})
        if (i + 1) % 5 == 0 or i + 1 == len(files):
            print(f"  {i+1}/{len(files)}  {f.parent.name}/{f.stem}  "
                  f"bodyPSNR={m['psnr_body']:.2f}  MAE={m['mae_body_hu']:.1f}", flush=True)

    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    agg = aggregate(rows)
    (out / "metrics.json").write_text(
        json.dumps({"aggregate": agg, "rows": rows,
                    "ckpt": a.ckpt, "split_file": a.split_file, "subset": a.subset,
                    "spatial_size": a.spatial_size, "cache_dir": a.cache_dir},
                   indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[{out.name}] subset={a.subset}")
    for anat in ("BRAIN", "PELVIS", "ALL"):
        if anat in agg:
            d = agg[anat]
            print(f"  {anat:7s} n={int(d['n']):2d}  bodyPSNR={d['psnr_body']:.2f}  "
                  f"bodyMAE={d['mae_body_hu']:.1f} HU")


if __name__ == "__main__":
    main()
