#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_refiner.py — 级联修正器在指定子集上的全卷推理与评估。

输出与 eval_unet.py 相同（volumes + metrics.json），可直接喂给
eval_official_protocol.py / diagnose_error.py。

用法：
    python scripts/eval_refiner.py --cache_dir ...\\cache256 ^
      --sct_dir eval_results\\SR2025_AB_perc_ALL\\volumes ^
      --split_file splits\\seed42_2025_AB.json --subset test ^
      --ckpt checkpoints\\AB_refiner\\best.pt --out eval_results\\SR2025_AB_refiner_TEST26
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

from models.refiner import HU_MAX, HU_MIN, HU_RANGE, RefinerUNet
from scripts.volume_infer import body_metrics, make_windows


@torch.no_grad()
def predict_refined(net, cb01, sct01, n_slices, dev, bs=8):
    D = cb01.shape[0]
    xs = make_windows(cb01, n_slices)
    outs = []
    for b0 in range(0, D, bs):
        xb = torch.cat([xs[b0:b0 + bs], sct01[b0:b0 + bs].unsqueeze(1)], 1).to(dev)
        outs.append(net(xb).float().cpu())
    return torch.cat(outs)[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--sct_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--subset", default="test", choices=["test", "val", "all"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_slices", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=8)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cargs = ck.get("args", {})
    n_slices = int(cargs.get("n_slices", a.n_slices))
    net = RefinerUNet(in_channels=n_slices + 1, base_ch=int(cargs.get("base_ch", 32))).to(dev)
    net.load_state_dict(ck["model_state_dict"])
    net.eval()

    cache_root = pathlib.Path(a.cache_dir) / "train" / "n5"
    sct_dir = pathlib.Path(a.sct_dir)
    split = json.loads(pathlib.Path(a.split_file).read_text(encoding="utf-8"))
    files = []
    for sub in cache_root.iterdir():
        if sub.is_dir():
            for f in sub.glob("*.npy"):
                files.append(f)
    if a.subset == "all":
        sel = files
    else:
        want = set(split[a.subset])
        sel = [f for f in files if f.stem in want]
    print(f"[refiner-eval] {len(sel)} 例", flush=True)

    out = pathlib.Path(a.out); vdir = out / "volumes"; vdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, f in enumerate(sorted(sel)):
        arr = np.load(f, mmap_mode="r")
        cb = torch.from_numpy(np.array(arr[0]))
        ct = torch.from_numpy(np.array(arr[1]))
        mk = torch.from_numpy(np.array(arr[2]))
        cb01 = ((cb - HU_MIN) / HU_RANGE) * mk
        ct01 = ((torch.clamp(ct, HU_MIN, HU_MAX) - HU_MIN) / HU_RANGE) * mk
        sct = np.clip(np.load(sct_dir / f"{f.stem}_sct.npy"), HU_MIN, HU_MAX)
        sct01 = (torch.from_numpy(sct.astype(np.float32)) - HU_MIN) / HU_RANGE
        pred = predict_refined(net, cb01, sct01, n_slices, dev, a.batch_size)
        m = body_metrics(pred, ct01, mk)
        sct_hu = np.where(mk.numpy() > 0, pred.numpy().astype(np.float32) * HU_RANGE + HU_MIN, HU_MIN)
        gt_hu = np.where(mk.numpy() > 0, ct.numpy().astype(np.float32), HU_MIN)
        np.save(vdir / f"{f.stem}_sct.npy", sct_hu)
        np.save(vdir / f"{f.stem}_gt.npy", gt_hu)
        np.save(vdir / f"{f.stem}_mask.npy", (mk.numpy() > 0).astype(np.float32))
        rows.append({"anatomy": f.parent.name, "subj_id": f.stem, **m})
        if (i + 1) % 5 == 0 or i + 1 == len(sel):
            print(f"  {i+1}/{len(sel)}  {f.stem}  bodyPSNR={m['psnr_body']:.2f}  "
                  f"MAE={m['mae_body_hu']:.1f}", flush=True)

    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    agg = {}
    for r in rows:
        agg.setdefault(r["anatomy"], []).append(r)
    agg["ALL"] = rows
    summary = {k: {"n": float(len(v)),
                   "psnr_body": float(np.mean([x["psnr_body"] for x in v])),
                   "mae_body_hu": float(np.mean([x["mae_body_hu"] for x in v]))}
               for k, v in agg.items()}
    (out / "metrics.json").write_text(json.dumps({"aggregate": summary, "rows": rows,
                                                  "ckpt": a.ckpt, "subset": a.subset},
                                                 indent=2, ensure_ascii=False), encoding="utf-8")
    for k, d in summary.items():
        print(f"  {k:7s} n={int(d['n']):3d}  bodyPSNR={d['psnr_body']:.2f}  "
              f"bodyMAE={d['mae_body_hu']:.1f} HU")


if __name__ == "__main__":
    main()
