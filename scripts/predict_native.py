#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""predict_native.py — 从原始 .mha/.nii.gz 直接产出预测 sCT（原网格），用于官方提交。

与训练/评估严格一致：
  - CBCT 逐体积 min-max 归一化，乘体掩膜
  - 逐层双线性缩放到 256×256（训练就是这样压成正方形的）
  - 5 层窗滑窗前向，输出 clamp 到 [0,1]
  - 结果双线性还原到原 (H,W)，写回原 spacing / origin / direction

用法：
    python scripts/predict_native.py --src <病例根目录> --out <输出目录> ^
      --ckpt "AB=checkpoints/AB_comp_perc_enc34/best.pt" ^
      --ckpt "HN=..." --ckpt "TH=..."

病例目录结构（官方 validation 就是这种）：
    <src>/<subj>/cbct.mha 或 cbct.nii.gz
    <src>/<subj>/mask.mha 或 mask.nii.gz
输出：
    <out>/<subj>.nii.gz   （与输入同几何）
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from models.enc_unet import build_net          # noqa: E402
from scripts.volume_infer import HU_MIN, HU_RANGE, predict_volume  # noqa: E402

IMG_EXT = (".mha", ".nii.gz", ".nrrd")


def find_one(d: pathlib.Path, stem: str):
    for e in IMG_EXT:
        p = d / f"{stem}{e}"
        if p.exists():
            return p
    return None


def anatomy_of(subj: str) -> str:
    u = subj.upper()
    for k in ("AB", "HN", "TH"):
        if k in u:
            return k
    return ""


def resize_stack(arr: np.ndarray, size: int, mode: str) -> np.ndarray:
    """(D,H,W) -> (D,size,size)，逐层插值（与训练一致）。"""
    t = torch.from_numpy(arr).float().unsqueeze(1)      # (D,1,H,W)
    if mode == "nearest":
        t = F.interpolate(t, size=(size, size), mode=mode)
    else:
        t = F.interpolate(t, size=(size, size), mode=mode, align_corners=False)
    return t.squeeze(1).numpy()


@torch.no_grad()
def run_case(cb_path, mk_path, net, dev, size=256, n_slices=5):
    im = sitk.ReadImage(str(cb_path))
    mk_im = sitk.ReadImage(str(mk_path))
    cb = sitk.GetArrayFromImage(im).astype(np.float32)          # (D,H,W)
    mk = (sitk.GetArrayFromImage(mk_im) > 0).astype(np.float32)
    if mk.shape != cb.shape:
        raise ValueError(f"mask {mk.shape} 与 cbct {cb.shape} 尺寸不一致: {cb_path}")
    D, H, W = cb.shape

    cb256 = resize_stack(cb, size, "bilinear")
    mk256 = resize_stack(mk, size, "nearest")
    lo, hi = float(cb.min()), float(cb.max())
    cb01 = ((cb256 - lo) / max(hi - lo, 1e-6)) * mk256

    pred = predict_volume(net, torch.from_numpy(cb01), n_slices, dev, batch_size=8)
    pred_hu = (pred.numpy() * HU_RANGE + HU_MIN) * mk256       # 体外置 -1024

    back = F.interpolate(torch.from_numpy(pred_hu).float().unsqueeze(1),
                         size=(H, W), mode="bilinear", align_corners=False).squeeze(1).numpy()
    out = sitk.GetImageFromArray(back.astype(np.float32))
    out.CopyInformation(im)                                     # 保留 spacing/origin/direction
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", action="append", default=[], help="ANAT=path")
    ap.add_argument("--default_ckpt", default="", help="找不到部位时用的 ckpt")
    ap.add_argument("--spatial_size", type=int, default=256)
    ap.add_argument("--in_channels", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = {}
    for spec in a.ckpt:
        k, _, p = spec.partition("=")
        ckpts[k.upper()] = p
    if a.default_ckpt:
        ckpts[""] = a.default_ckpt

    nets = {}

    def get_net(anat: str):
        key = anat if anat in ckpts else ""
        if key not in ckpts:
            raise SystemExit(f"没有 {anat!r} 的 checkpoint，请用 --ckpt {anat}=... 指定")
        if key not in nets:
            ck = torch.load(ckpts[key], map_location=dev, weights_only=False)
            net = build_net(ck.get("args", {}), in_channels=a.in_channels, device=dev)
            net.load_state_dict(ck["model_state_dict"])
            net.eval()
            nets[key] = net
            print(f"[ckpt] {anat or 'default'} <- {ckpts[key]} (step={ck.get('step')})", flush=True)
        return nets[key]

    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    subs = sorted([d for d in src.iterdir() if d.is_dir()])
    if a.limit:
        subs = subs[: a.limit]
    ok = bad = 0
    for d in subs:
        f_cb, f_mk = find_one(d, "cbct"), find_one(d, "mask")
        if f_cb is None or f_mk is None:
            print(f"[skip] {d.name}: 缺 cbct/mask")
            bad += 1
            continue
        anat = anatomy_of(d.name)
        try:
            img = run_case(f_cb, f_mk, get_net(anat), dev, a.spatial_size, a.in_channels)
            dst = out / f"{d.name}.nii.gz"
            sitk.WriteImage(img, str(dst))
            ok += 1
            if ok % 10 == 0:
                print(f"  {ok}/{len(subs)}  {d.name}  {img.GetSize()}", flush=True)
        except Exception as e:                                   # noqa: BLE001
            print(f"[fail] {d.name}: {type(e).__name__}: {e}", flush=True)
            bad += 1
    print(f"[done] ok={ok} failed={bad} -> {out}")


if __name__ == "__main__":
    main()
