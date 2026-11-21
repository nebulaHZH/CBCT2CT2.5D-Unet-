#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_refiner3d.py — 3D 残差修正器（cascade v2）：用 3D 上下文修正 2.5D sCT。

动机：2.5D 的级联（2D refiner）已带来 AB −4.4 HU；3D refiner 虽小，但能看到 z 方向的
连续性，可能进一步压低脂肪/骨的界面误差，且显存开销远小于 3D 生成器。

输入：CBCT 3D patch + 一阶段 sCT 3D patch（2 通道）
输出：残差 3D patch（限幅 ±0.12），refined = clamp(sct + res)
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


class DS3D(Dataset):
    def __init__(self, pairs, pz=16, pxy=96):
        self.pairs = pairs
        self.pz, self.pxy = pz, pxy

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        arr_p, sct_p = self.pairs[i]
        arr = np.load(arr_p, mmap_mode="r")
        sct = np.load(sct_p)
        _, D, H, W = arr.shape
        dz = min(self.pz, D)
        z0 = int(torch.randint(0, D - dz + 1, (1,)).item()) if D > dz else 0
        y0 = int(torch.randint(0, H - self.pxy + 1, (1,)).item())
        x0 = int(torch.randint(0, W - self.pxy + 1, (1,)).item())
        w = np.array(arr[:, z0:z0 + dz, y0:y0 + self.pxy, x0:x0 + self.pxy])
        cb = torch.from_numpy(w[0]); ct = torch.from_numpy(w[1]); mk = torch.from_numpy(w[2])
        s = np.clip(np.array(sct[z0:z0 + dz, y0:y0 + self.pxy, x0:x0 + self.pxy]),
                    HU_MIN, HU_MAX)
        cb01 = ((cb - HU_MIN) / HU_RANGE) * mk
        sct01 = (torch.from_numpy(s.astype(np.float32)) - HU_MIN) / HU_RANGE
        ct01 = ((torch.clamp(ct, HU_MIN, HU_MAX) - HU_MIN) / HU_RANGE) * mk
        x = torch.stack([cb01, sct01], 0)
        return {"x": x, "y": ct01.unsqueeze(0), "m": mk.unsqueeze(0)}


def build_pairs(cache_root: pathlib.Path, sct_dir: pathlib.Path, subjects):
    out = []
    for sub in cache_root.iterdir():
        if sub.is_dir():
            for f in sub.glob("*.npy"):
                if f.stem in subjects:
                    s = sct_dir / f"{f.stem}_sct.npy"
                    if s.is_file():
                        out.append((f, s))
    return sorted(out)


def build_net(base=16):
    net = UNet(spatial_dims=3, in_channels=2, out_channels=1,
               channels=(base, base * 2, base * 4), strides=(2, 2, 2),
               num_res_units=2)
    # 零初始化最后一层：初始残差为 0（等价于一阶段输出），避免随机残差把输入打坏
    for m in reversed(list(net.modules())):
        if isinstance(m, torch.nn.Conv3d):
            torch.nn.init.zeros_(m.weight)
            torch.nn.init.zeros_(m.bias)
            break
    return net


@torch.no_grad()
def predict(net, cb01, sct01, pz, pxy, dev, bs=8):
    D, H, W = cb01.shape
    acc = torch.zeros(D, H, W); cnt = torch.zeros(D, H, W)
    zs = list(range(0, max(D - pz, 0) + 1, max(pz // 2, 1)))
    ys = list(range(0, max(H - pxy, 0) + 1, pxy // 2))
    xs = list(range(0, max(W - pxy, 0) + 1, pxy // 2))
    batch = []
    meta = []
    for z0 in zs:
        for y0 in ys:
            for x0 in xs:
                x = torch.stack([cb01[z0:z0 + pz, y0:y0 + pxy, x0:x0 + pxy],
                                 sct01[z0:z0 + pz, y0:y0 + pxy, x0:x0 + pxy]], 0)
                batch.append(x); meta.append((z0, y0, x0))
                if len(batch) >= bs:
                    out = net(torch.stack(batch).to(dev)).float().cpu()[:, 0]
                    for o, (z, y, x) in zip(out, meta):
                        acc[z:z + pz, y:y + pxy, x:x + pxy] += o
                        cnt[z:z + pz, y:y + pxy, x:x + pxy] += 1
                    batch, meta = [], []
    if batch:
        out = net(torch.stack(batch).to(dev)).float().cpu()[:, 0]
        for o, (z, y, x) in zip(out, meta):
            acc[z:z + pz, y:y + pxy, x:x + pxy] += o
            cnt[z:z + pz, y:y + pxy, x:x + pxy] += 1
    sct = sct01
    return acc / cnt.clamp(min=1)


class Res3D(torch.nn.Module):
    def __init__(self, net, max_res: float = 0.12):
        super().__init__()
        self.net = net
        self.max_res = float(max_res)

    def forward(self, x):
        sct = x[:, 1:2]
        res = torch.tanh(self.net(x)) * self.max_res
        return torch.clamp(sct + res, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--sct_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--num_steps", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pz", type=int, default=16)
    ap.add_argument("--pxy", type=int, default=96)
    ap.add_argument("--base_ch", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--exp_name", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = pathlib.Path(a.cache_dir) / "train" / "n5"
    sct_dir = pathlib.Path(a.sct_dir)
    split = json.loads(pathlib.Path(a.split_file).read_text(encoding="utf-8"))
    tr = build_pairs(root, sct_dir, set(split["train"]))
    va = build_pairs(root, sct_dir, set(split["val"]))
    print(f"[ref3d] train {len(tr)}, val {len(va)}", flush=True)

    dl = DataLoader(DS3D(tr, a.pz, a.pxy), batch_size=a.batch_size, shuffle=True,
                    num_workers=a.num_workers, pin_memory=True, drop_last=True)
    net = Res3D(build_net(a.base_ch)).to(dev)
    print(f"[ref3d] params {sum(p.numel() for p in net.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.num_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    out = pathlib.Path("checkpoints") / a.exp_name; out.mkdir(parents=True, exist_ok=True)

    def loss_fn(pred, y, m):
        return ((pred - y).abs() * m).sum() / m.sum().clamp(min=1.0)

    @torch.no_grad()
    def evaluate():
        net.eval()
        rows = []
        for f, s in va:
            arr = np.load(f, mmap_mode="r")
            cb = torch.from_numpy(np.array(arr[0])); mk = torch.from_numpy(np.array(arr[2]))
            ct = torch.from_numpy(np.array(arr[1]))
            sc = torch.from_numpy(np.clip(np.load(s), HU_MIN, HU_MAX).astype(np.float32))
            cb01 = ((cb - HU_MIN) / HU_RANGE) * mk
            sct01 = (sc - HU_MIN) / HU_RANGE
            ct01 = ((torch.clamp(ct, HU_MIN, HU_MAX) - HU_MIN) / HU_RANGE) * mk
            pred = predict(net, cb01, sct01, a.pz, a.pxy, dev)
            rows.append({"subj": f.stem, **body_metrics(pred, ct01, mk)})
        net.train()
        return rows

    best = -1e9; step = 0; t0 = time.time()
    net.train()
    pbar = tqdm(total=a.num_steps, ncols=100, desc="ref3d")
    while step < a.num_steps:
        for b in dl:
            if step >= a.num_steps:
                break
            x = b["x"].to(dev); y = b["y"].to(dev); m = b["m"].to(dev)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                pred = net(x)
                loss = loss_fn(pred.float(), y, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            step += 1; pbar.update(1)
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
                    best = psnr; torch.save(ck, out / "best.pt"); print(f"  [best] {psnr:.2f}", flush=True)
    print(f"[done] {step} steps in {(time.time()-t0)/3600:.2f} h best={best:.2f}", flush=True)


if __name__ == "__main__":
    main()
