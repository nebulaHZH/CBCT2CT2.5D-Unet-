#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""inflate_2d_to_3d.py — 把 2.5D 的成分分解 UNet（backbone.*）"膨胀"成 3D UNet 初始化。

思路：2D conv (out,in,kh,kw) → 3D conv (out,in,kh,kw,1)（深度 1，等价于无 z 混合的初始化），
先把 2.5D 学到的滤波器搬到 3D，再用 3D 训练把 z 混合学出来。这是让 3D 在有限步数内追上 2.5D
的常用技巧（I3D 膨胀初始化）。

用法：
    python scripts/inflate_2d_to_3d.py --ckpt checkpoints/AB_comp_perc/best.pt ^
      --base_ch 64 --out checkpoints/AB_3d_inflated.pt
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import torch
from monai.networks.nets import UNet

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def inflate(w: torch.Tensor) -> torch.Tensor:
    """4D 2D conv 权重 → 5D 3D 权重（depth=1）。"""
    if w.dim() == 4:
        return w.unsqueeze(-1)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base_ch", type=int, default=64)
    ap.add_argument("--num_res_units", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    net = UNet(spatial_dims=3, in_channels=1, out_channels=1,
               channels=(a.base_ch, a.base_ch * 2, a.base_ch * 4, a.base_ch * 8),
               strides=(2, 2, 2), num_res_units=a.num_res_units)
    target = net.state_dict()

    new = {}
    matched = skipped = 0
    for k, v in sd.items():
        if not k.startswith("backbone."):
            continue
        tk = k[len("backbone."):]
        if tk not in target:
            skipped += 1
            continue
        try:
            infl = inflate(v)
            if tuple(infl.shape) == tuple(target[tk].shape):
                new[tk] = infl
                matched += 1
            else:
                skipped += 1
        except Exception:  # noqa: BLE001
            skipped += 1
    missing = [k for k in target if k not in new]
    net.load_state_dict(new, strict=False)
    torch.save({"model_state_dict": net.state_dict(),
                "args": {"base_ch": a.base_ch, "num_res_units": a.num_res_units,
                         "in_channels": 1, "model": "unet"}},
               a.out)
    print(f"[inflate] matched={matched} skipped={skipped} missing={len(missing)} -> {a.out}")


if __name__ == "__main__":
    main()
