#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train3d.py — 3D patch U-Net 最小验证（决定"要不要换范式"的关键实验）。

与 2.5D 的区别：真正的 3D 卷积在 z 方向共享权重，而不是把 5 层当通道。
输入 (1, Z, H, W) 的 CBCT patch，输出同尺寸 CT（HU01）。

用法：
    python -u train3d.py --cache_dir ...\\cache256 --split_file splits\\seed42_2025_AB.json ^
      --anatomy AB --num_steps 8000 --patch_z 16 --patch_xy 128 --exp_name AB_3d
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import UNet
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from scripts.volume_infer import HU_MAX, HU_MIN, HU_RANGE, body_metrics  # noqa: E402
from models.gan3d import PatchDiscriminator3D, d_loss, g_adv_loss  # noqa: E402
from models.perceptual import VGGPerceptual, ssim_loss  # noqa: E402


class Patch3D(Dataset):
    def __init__(self, files: list[pathlib.Path], pz: int, pxy: int):
        self.files = files
        self.pz = pz
        self.pxy = pxy

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        arr = np.load(self.files[i], mmap_mode="r")
        _, D, H, W = arr.shape
        dz = min(self.pz, D)
        z0 = int(torch.randint(0, D - dz + 1, (1,)).item()) if D > dz else 0
        y0 = int(torch.randint(0, H - self.pxy + 1, (1,)).item())
        x0 = int(torch.randint(0, W - self.pxy + 1, (1,)).item())
        w = np.array(arr[:, z0:z0 + dz, y0:y0 + self.pxy, x0:x0 + self.pxy])
        cb = torch.from_numpy(w[0]); ct = torch.from_numpy(w[1]); mk = torch.from_numpy(w[2])
        cb01 = ((cb - HU_MIN) / HU_RANGE) * mk
        ct01 = ((torch.clamp(ct, HU_MIN, HU_MAX) - HU_MIN) / HU_RANGE) * mk
        return {"x": cb01.unsqueeze(0), "y": ct01.unsqueeze(0), "m": mk.unsqueeze(0)}


def sobel3d(x):
    kz = torch.tensor([[[-1., 0., 1.]]], device=x.device).view(1, 1, 3)
    ky = torch.tensor([[[-1.], [0.], [1.]]], device=x.device).view(1, 1, 3)
    kx = torch.tensor([[[-1., 0., 1.]]], device=x.device).view(1, 1, 1, 3)
    gz = F.conv3d(x, kz.view(1, 1, 3, 1, 1), padding=(1, 0, 0))
    gy = F.conv3d(x, ky.view(1, 1, 1, 3, 1), padding=(0, 1, 0))
    gx = F.conv3d(x, kx.view(1, 1, 1, 1, 3), padding=(0, 0, 1))
    return torch.sqrt(gx * gx + gy * gy + gz * gz + 1e-6)


def build_files(cache_root: pathlib.Path, subjects: set[str]) -> list[pathlib.Path]:
    out = []
    for sub in cache_root.iterdir():
        if sub.is_dir():
            for f in sub.glob("*.npy"):
                if f.stem in subjects:
                    out.append(f)
    return sorted(out)


@torch.no_grad()
def infer_volume(net, cb01: torch.Tensor, pz: int, pxy: int, dev, stride_z=8, stride_xy=64):
    _, D, H, W = cb01.shape
    acc = torch.zeros(D, H, W)
    cnt = torch.zeros(D, H, W)
    for z0 in range(0, max(D - pz, 0) + 1, stride_z):
        for y0 in range(0, max(H - pxy, 0) + 1, stride_xy):
            for x0 in range(0, max(W - pxy, 0) + 1, stride_xy):
                patch = cb01[:, z0:z0 + pz, y0:y0 + pxy, x0:x0 + pxy].unsqueeze(0).to(dev)
                out = net(patch).float().cpu()[0, 0]
                acc[z0:z0 + pz, y0:y0 + pxy, x0:x0 + pxy] += out
                cnt[z0:z0 + pz, y0:y0 + pxy, x0:x0 + pxy] += 1
    return acc / cnt.clamp(min=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--anatomy", default="AB")
    ap.add_argument("--num_steps", type=int, default=8000)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patch_z", type=int, default=16)
    ap.add_argument("--patch_xy", type=int, default=128)
    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--hf_weight", type=float, default=0.15)
    ap.add_argument("--adv_weight", type=float, default=0.0,
                    help=">0 时加入 3D PatchGAN 对抗损失（建议 0.02~0.1）")
    ap.add_argument("--d_lr", type=float, default=1e-4)
    ap.add_argument("--perc_weight", type=float, default=0.0,
                    help=">0 时在中间层切片上加 VGG 感知损失")
    ap.add_argument("--ssim_weight", type=float, default=0.0)
    ap.add_argument("--init_ckpt", type=str, default="",
                    help="用 inflated 的 3D 权重初始化（scripts/inflate_2d_to_3d.py 生成）")
    ap.add_argument("--exp_name", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_root = pathlib.Path(a.cache_dir) / "train" / "n5"
    split = json.loads(pathlib.Path(a.split_file).read_text(encoding="utf-8"))
    tr = build_files(cache_root, set(split["train"]))
    va = build_files(cache_root, set(split["val"]))
    print(f"[3d] train {len(tr)}, val {len(va)}", flush=True)

    ds = Patch3D(tr, a.patch_z, a.patch_xy)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                    pin_memory=True, drop_last=True)
    net = UNet(spatial_dims=3, in_channels=1, out_channels=1,
               channels=(a.base_ch, a.base_ch * 2, a.base_ch * 4, a.base_ch * 8),
               strides=(2, 2, 2), num_res_units=2).to(dev)
    print(f"[3d] params {sum(p.numel() for p in net.parameters()):,}", flush=True)
    if a.init_ckpt:
        ck = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model_state_dict"], strict=False)
        print(f"[init] inflated from {a.init_ckpt}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.num_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    disc = None
    opt_d = None
    if a.adv_weight > 0:
        disc = PatchDiscriminator3D(1, 32).to(dev)
        opt_d = torch.optim.Adam(disc.parameters(), lr=a.d_lr, betas=(0.5, 0.999))
        print(f"[3d-gan] adv_weight={a.adv_weight} d_lr={a.d_lr}", flush=True)
    vgg = None
    if a.perc_weight > 0:
        vgg = VGGPerceptual().to(dev)
        print(f"[3d-perc] vgg weight={a.perc_weight} ssim={a.ssim_weight}", flush=True)

    out = pathlib.Path("checkpoints") / a.exp_name
    out.mkdir(parents=True, exist_ok=True)

    def loss_fn(pred, gt, m):
        l1 = ((pred - gt).abs() * m).sum() / m.sum().clamp(min=1.0)
        hf = ((sobel3d(pred) - sobel3d(gt)).abs() * m).sum() / m.sum().clamp(min=1.0)
        return l1 + a.hf_weight * hf

    @torch.no_grad()
    def evaluate():
        net.eval()
        rows = []
        for f in va:
            arr = np.load(f, mmap_mode="r")
            cb = torch.from_numpy(np.array(arr[0])); ct = torch.from_numpy(np.array(arr[1]))
            mk = torch.from_numpy(np.array(arr[2]))
            cb01 = ((cb - HU_MIN) / HU_RANGE) * mk
            ct01 = ((torch.clamp(ct, HU_MIN, HU_MAX) - HU_MIN) / HU_RANGE) * mk
            pred = infer_volume(net, cb01.unsqueeze(0), a.patch_z, a.patch_xy, dev)
            m = body_metrics(pred, ct01, mk)
            rows.append({"subj": f.stem, **m})
        net.train()
        return rows

    best = -1e9
    step = 0
    t0 = time.time()
    net.train()
    pbar = tqdm(total=a.num_steps, ncols=100, desc="3d")
    while step < a.num_steps:
        for b in dl:
            if step >= a.num_steps:
                break
            x = b["x"].to(dev, non_blocking=True)
            y = b["y"].to(dev, non_blocking=True)
            m = b["m"].to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                pred = net(x)
                loss = loss_fn(pred.float(), y, m)
            if vgg is not None:
                zc = pred.shape[2] // 2
                with torch.autocast("cuda", enabled=False):
                    loss = loss + a.perc_weight * vgg(pred.float()[:, :, zc],
                                                      y[:, :, zc])
                    if a.ssim_weight > 0:
                        loss = loss + a.ssim_weight * ssim_loss(
                            pred.float()[:, :, zc], y[:, :, zc], m[:, :, zc])
            if disc is not None:
                with torch.autocast("cuda", enabled=False):
                    ld = d_loss(disc(y), disc(pred.detach().float()))
                opt_d.zero_grad(set_to_none=True)
                ld.backward()
                opt_d.step()
                with torch.autocast("cuda", enabled=False):
                    loss = loss + a.adv_weight * g_adv_loss(disc(pred.float()))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            pbar.update(1)
            if step % 100 == 0:
                pbar.set_postfix(loss=f"{loss.item():.5f}")
            if step % a.eval_every == 0 or step == a.num_steps:
                rows = evaluate()
                psnr = float(np.mean([r["psnr_body"] for r in rows]))
                mae = float(np.mean([r["mae_body_hu"] for r in rows]))
                print(f"[eval {step}] val PSNR={psnr:.2f} MAE={mae:.1f}", flush=True)
                ck = {"model_state_dict": net.state_dict(), "step": step,
                      "psnr_body": psnr, "mae_body_hu": mae, "args": vars(a)}
                torch.save(ck, out / "latest.pt")
                if psnr > best:
                    best = psnr
                    torch.save(ck, out / "best.pt")
                    print(f"  [best] {psnr:.2f}", flush=True)
    print(f"[done] {step} steps in {(time.time()-t0)/3600:.2f} h best={best:.2f}", flush=True)


if __name__ == "__main__":
    main()
