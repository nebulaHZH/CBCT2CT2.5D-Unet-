#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_refiner.py — 第二阶段残差修正（cascade）训练与全卷验证。

依赖：先用 eval_unet.py --subset all 生成一阶段 sCT 体积：
    python scripts/eval_unet.py --cache_dir ... --ckpt checkpoints/AB_comp/best.pt ^
      --split_file splits/seed42_2025_AB.json --subset all ^
      --out eval_results/SR2025_AB_stage1_ALL

用法：
    python -u scripts/train_refiner.py --cache_dir ...\cache256 ^
      --sct_dir eval_results/SR2025_AB_stage1_ALL/volumes ^
      --split_file splits\seed42_2025_AB.json --num_steps 6000 --exp_name AB_refiner
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from models.refiner import HU_MAX, HU_MIN, HU_RANGE, RefinerUNet
from scripts.volume_infer import body_metrics, make_windows


class RefinerDS(Dataset):
    def __init__(self, pairs: list[tuple[pathlib.Path, pathlib.Path]],
                 n_slices: int = 5):
        self.files = pairs
        self.n = n_slices

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        arr_p, sct_p = self.files[i]
        arr = np.load(arr_p, mmap_mode="r")
        D = int(arr.shape[1])
        n = min(self.n, D)
        st = int(torch.randint(0, D - n + 1, (1,)).item()) if D > n else 0
        w = np.array(arr[:, st:st + n])
        cb = torch.from_numpy(w[0]); ct = torch.from_numpy(w[1]); mk = torch.from_numpy(w[2])
        sct = np.load(sct_p)[st:st + n]
        sct = np.clip(sct.astype(np.float32), HU_MIN, HU_MAX)
        sct01 = (torch.from_numpy(sct) - HU_MIN) / HU_RANGE
        cb01 = ((cb - HU_MIN) / HU_RANGE) * mk
        ct01 = ((torch.clamp(ct, HU_MIN, HU_MAX) - HU_MIN) / HU_RANGE) * mk
        c = w.shape[1] // 2
        x = torch.cat([cb01, sct01[c:c + 1]], 0)          # (n+1,H,W)
        y = ct01[c:c + 1]
        return {"x": x, "y": y, "m": mk[c:c + 1], "subj": sct_p.stem}


@torch.no_grad()
def predict_refined(net, cb01, sct01, n_slices, dev, bs=8):
    D = cb01.shape[0]
    xs = make_windows(cb01, n_slices)                     # (D,n,H,W)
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
    ap.add_argument("--num_steps", type=int, default=6000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n_slices", type=int, default=5)
    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--soft_tissue_weight", type=float, default=2.0)
    ap.add_argument("--bone_weight", type=float, default=0.0,
                    help=">0 时对骨区体素（GT>200 HU）额外加权")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--exp_name", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proj = pathlib.Path(__file__).resolve().parents[1]
    cache_root = pathlib.Path(a.cache_dir) / "train" / f"n{a.n_slices}"
    # 缓存目录是 n5，与 n_slices 无关；若不存在则回退到 n5
    if not cache_root.is_dir():
        cache_root = pathlib.Path(a.cache_dir) / "train" / "n5"
    sct_dir = pathlib.Path(a.sct_dir)
    split = json.loads(pathlib.Path(a.split_file).read_text(encoding="utf-8"))

    # 按部位目录收集（split 里的 subject 跨 anatomy 子目录）
    all_map = {}
    for sub in cache_root.iterdir():
        if sub.is_dir():
            for f in sub.glob("*.npy"):
                all_map[f.stem] = (sub.name, f)
    tr = [s for s in split["train"] if s in all_map]
    va = [s for s in split["val"] if s in all_map]
    print(f"[refiner] train {len(tr)}, val {len(va)}", flush=True)

    ds = RefinerDS([(all_map[s][1], sct_dir / f"{s}_sct.npy")
                    for s in tr if (sct_dir / f"{s}_sct.npy").is_file()], a.n_slices)
    if len(ds) == 0:
        raise SystemExit("没有可用的 (cache, sct) 对，检查 --sct_dir 与 split")
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                    pin_memory=True, drop_last=True)

    net = RefinerUNet(in_channels=a.n_slices + 1, base_ch=a.base_ch).to(dev)
    print(f"[refiner] params {sum(p.numel() for p in net.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.num_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    out = pathlib.Path(a.out) / a.exp_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps({"train": tr, "val": va}), encoding="utf-8")

    def weighted_l1(pred, gt, m):
        w = m * (1.0 + (a.soft_tissue_weight - 1.0) * (gt.abs() < 100.0 / 4095).float())
        if a.bone_weight > 0:
            w = w * (1.0 + a.bone_weight * (gt > 200.0 / 4095).float())
        return ((pred - gt).abs() * w).sum() / w.sum().clamp(min=1.0)

    @torch.no_grad()
    def evaluate(files):
        net.eval()
        rows = []
        for s in files:
            anat, f = all_map[s]
            arr = np.load(f, mmap_mode="r")
            cb = torch.from_numpy(np.array(arr[0]))
            ct = torch.from_numpy(np.array(arr[1]))
            mk = torch.from_numpy(np.array(arr[2]))
            cb01 = ((cb - HU_MIN) / HU_RANGE) * mk
            ct01 = ((torch.clamp(ct, HU_MIN, HU_MAX) - HU_MIN) / HU_RANGE) * mk
            sct = np.clip(np.load(sct_dir / f"{s}_sct.npy"), HU_MIN, HU_MAX)
            sct01 = (torch.from_numpy(sct.astype(np.float32)) - HU_MIN) / HU_RANGE
            pred = predict_refined(net, cb01, sct01, a.n_slices, dev)
            m = body_metrics(pred, ct01, mk)
            rows.append({"subj": s, "anatomy": anat, **m})
        net.train()
        return rows

    best = -1e9
    step = 0
    t0 = time.time()
    net.train()
    pbar = tqdm(total=a.num_steps, ncols=100, desc="refiner")
    while step < a.num_steps:
        for b in dl:
            if step >= a.num_steps:
                break
            x = b["x"].to(dev, non_blocking=True)
            y = b["y"].to(dev, non_blocking=True)
            m = b["m"].to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                pred = net(x)
                loss = weighted_l1(pred.float(), y, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            pbar.update(1)
            if step % 100 == 0:
                pbar.set_postfix(loss=f"{loss.item():.5f}", lr=f"{sched.get_last_lr()[0]:.1e}")
            if step % a.eval_every == 0 or step == a.num_steps:
                rows = evaluate(va)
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
    print(f"[done] {step} steps in {(time.time()-t0)/3600:.2f} h  best={best:.2f}", flush=True)


if __name__ == "__main__":
    main()
