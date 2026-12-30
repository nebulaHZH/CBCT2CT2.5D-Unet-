#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_anat_teacher.py — Train frozen differentiable AnatPerceptNet (2.5D or 3D)
STRICTLY on `split["train"]` (618 GT CTs + TotalSegmentator masks) with zero validation/test leakage.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "exp_v9_rank6") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v9_rank6"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from anat_teacher import AnatPerceptNet25D, AnatPerceptNet3D, HU_MIN, HU_RANGE
from organ_vocab import NUM_CLASSES, remap_to_compact


def _pad_hw(arr: np.ndarray, min_h: int, min_w: int, val: float) -> np.ndarray:
    h, w = arr.shape[-2:]
    ph, pw = max(0, min_h - h), max(0, min_w - w)
    if ph == 0 and pw == 0:
        return arr
    pt, pl = ph // 2, pw // 2
    pads = [(0, 0)] * (arr.ndim - 2) + [(pt, ph - pt), (pl, pw - pl)]
    return np.pad(arr, pads, mode="constant", constant_values=val)


def _pad_3d(arr: np.ndarray, md: int, mh: int, mw: int, val: float) -> np.ndarray:
    d, h, w = arr.shape
    pd, ph, pw = max(0, md - d), max(0, mh - h), max(0, mw - w)
    if pd == 0 and ph == 0 and pw == 0:
        return arr
    ptd, pth, ptw = pd // 2, ph // 2, pw // 2
    return np.pad(arr, ((ptd, pd - ptd), (pth, ph - pth), (ptw, pw - ptw)), mode="constant", constant_values=val)


class Teacher25DDataset(Dataset):
    def __init__(self, native_dir: pathlib.Path, ts_dir: pathlib.Path, subjects: list[str], patch: int = 384, augment: bool = True):
        self.patch = int(patch)
        self.augment = bool(augment)
        self.items = []
        for s in sorted(subjects):
            anat = s[1:3]
            np_p = native_dir / "train" / anat / f"{s}.npy"
            seg_p = ts_dir / anat / f"{s}.npz"
            if np_p.is_file() and seg_p.is_file():
                self.items.append((s, np_p, seg_p))
        if not self.items:
            raise RuntimeError("No paired GT CT + TS masks found for 2.5D teacher!")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        _, np_p, seg_p = self.items[i]
        arr = np.load(np_p, mmap_mode="r")
        seg_vol = np.load(seg_p)["seg"]
        try:
            _, d, h, w = arr.shape
            mk_any = (arr[2] > 0).any(axis=(1, 2))
            az = np.flatnonzero(mk_any)
            zc = int(az[random.randrange(len(az))]) if (self.augment and len(az) > 0) else (int(az[len(az) // 2]) if len(az) > 0 else d // 2)
            zs = [max(0, min(d - 1, z)) for z in (zc - 1, zc, zc + 1)]
            ct3 = np.stack([np.array(arr[1, z], dtype=np.float32) for z in zs], axis=0)
            mk3 = np.stack([(np.array(arr[2, z], dtype=np.float32) > 0.5).astype(np.float32) for z in zs], axis=0)
            seg_c = remap_to_compact(seg_vol[zc])
        finally:
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()
            del arr

        p = self.patch
        ct3 = _pad_hw(ct3, p, p, HU_MIN)
        mk3 = _pad_hw(mk3, p, p, 0.0)
        seg_c = _pad_hw(seg_c, p, p, 0)
        _, hp, wp = ct3.shape

        if hp == p and wp == p:
            y0 = x0 = 0
        elif not self.augment:
            y0 = (hp - p) // 2
            x0 = (wp - p) // 2
        else:
            ys, xs = np.nonzero(mk3[1] > 0.5)
            if len(ys) > 0 and random.random() < 0.9:
                k = random.randrange(len(ys))
                y0 = max(0, min(hp - p, int(ys[k]) - p // 2 + random.randint(-p // 4, p // 4)))
                x0 = max(0, min(wp - p, int(xs[k]) - p // 2 + random.randint(-p // 4, p // 4)))
            else:
                y0, x0 = random.randint(0, hp - p), random.randint(0, wp - p)

        ct_t = torch.from_numpy(np.clip((ct3[:, y0:y0+p, x0:x0+p] - HU_MIN) / HU_RANGE, 0.0, 1.0) * mk3[:, y0:y0+p, x0:x0+p])
        seg_t = torch.from_numpy(seg_c[y0:y0+p, x0:x0+p].astype(np.int64))
        mk_t = torch.from_numpy(mk3[1:2, y0:y0+p, x0:x0+p].astype(np.float32))

        if self.augment:
            if random.random() < 0.5:
                ct_t = ct_t.flip(-1)
                seg_t = seg_t.flip(-1)
                mk_t = mk_t.flip(-1)
            # Small intensity augmentation so teacher stays robust to slightly noisy sCT!
            if random.random() < 0.6:
                shift = random.uniform(-0.025, 0.025)
                scale = random.uniform(0.95, 1.05)
                ct_t = torch.clamp(ct_t * scale + shift, 0.0, 1.0) * mk_t
            if random.random() < 0.4:
                ct_t = torch.clamp(ct_t + torch.randn_like(ct_t) * 0.006, 0.0, 1.0) * mk_t
        return ct_t, seg_t, mk_t


class Teacher3DDataset(Dataset):
    def __init__(self, native_dir: pathlib.Path, ts_dir: pathlib.Path, subjects: list[str], pz: int = 32, pxy: int = 160, augment: bool = True):
        self.pz, self.pxy = int(pz), int(pxy)
        self.augment = bool(augment)
        self.items = []
        for s in sorted(subjects):
            anat = s[1:3]
            np_p = native_dir / "train" / anat / f"{s}.npy"
            seg_p = ts_dir / anat / f"{s}.npz"
            if np_p.is_file() and seg_p.is_file():
                self.items.append((s, np_p, seg_p))
        if not self.items:
            raise RuntimeError("No paired GT CT + TS masks found for 3D teacher!")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        _, np_p, seg_p = self.items[i]
        arr = np.load(np_p)
        ct_vol = arr[1].astype(np.float32)
        mk_vol = (arr[2] > 0).astype(np.float32)
        seg_vol = remap_to_compact(np.load(seg_p)["seg"])

        pz, pxy = self.pz, self.pxy
        ct_vol = _pad_3d(ct_vol, pz, pxy, pxy, HU_MIN)
        mk_vol = _pad_3d(mk_vol, pz, pxy, pxy, 0.0)
        seg_vol = _pad_3d(seg_vol, pz, pxy, pxy, 0)
        dp, hp, wp = ct_vol.shape

        if self.augment:
            fg = np.argwhere(mk_vol > 0.5) if random.random() < 0.9 else np.empty((0, 3))
            if len(fg) > 0:
                zc, yc, xc = fg[random.randrange(len(fg))]
                z0 = max(0, min(dp - pz, int(zc) - pz // 2 + random.randint(-pz // 4, pz // 4)))
                y0 = max(0, min(hp - pxy, int(yc) - pxy // 2 + random.randint(-pxy // 4, pxy // 4)))
                x0 = max(0, min(wp - pxy, int(xc) - pxy // 2 + random.randint(-pxy // 4, pxy // 4)))
            else:
                z0, y0, x0 = random.randint(0, dp - pz), random.randint(0, hp - pxy), random.randint(0, wp - pxy)
        else:
            z0 = (dp - pz) // 2
            y0 = (hp - pxy) // 2
            x0 = (wp - pxy) // 2

        sl = (slice(z0, z0 + pz), slice(y0, y0 + pxy), slice(x0, x0 + pxy))
        mk_t = torch.from_numpy(mk_vol[sl].copy()).unsqueeze(0)
        ct_t = torch.from_numpy(np.clip((ct_vol[sl] - HU_MIN) / HU_RANGE, 0.0, 1.0)).unsqueeze(0) * mk_t
        seg_t = torch.from_numpy(seg_vol[sl].astype(np.int64))

        if self.augment:
            if random.random() < 0.5:
                ct_t = ct_t.flip(-1); mk_t = mk_t.flip(-1); seg_t = seg_t.flip(-1)
            if random.random() < 0.6:
                ct_t = torch.clamp(ct_t * random.uniform(0.95, 1.05) + random.uniform(-0.025, 0.025), 0.0, 1.0) * mk_t
            if random.random() < 0.4:
                ct_t = torch.clamp(ct_t + torch.randn_like(ct_t) * 0.006, 0.0, 1.0) * mk_t
        return ct_t, seg_t, mk_t


def dice_loss_multiclass(logits: torch.Tensor, target: torch.Tensor, mk: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Batch-level soft Dice over present foreground classes inside body mask."""
    probs = F.softmax(logits.float(), dim=1)
    c = probs.shape[1]
    dims = (0,) + tuple(range(2, probs.ndim))
    m = mk.float()
    # One-hot target via scatter
    oh = torch.zeros_like(probs)
    oh.scatter_(1, target.unsqueeze(1), 1.0)
    inter = (probs[:, 1:] * oh[:, 1:] * m).sum(dim=dims)
    denom = ((probs[:, 1:] + oh[:, 1:]) * m).sum(dim=dims)
    present = oh[:, 1:].sum(dim=dims) > 0
    if not present.any():
        return logits.new_zeros(())
    d = (2.0 * inter[present] + eps) / (denom[present] + eps)
    return 1.0 - d.mean()


@torch.no_grad()
def eval_val_dice(net: nn.Module, loader: DataLoader, dev: torch.device, is_3d: bool = False, n_batches: int = 16) -> float:
    net.eval()
    dices = []
    for i, (ct, seg, mk) in enumerate(loader):
        if i >= n_batches:
            break
        ct, seg, mk = ct.to(dev), seg.to(dev), mk.to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            logits = net(ct)
        pred = logits.argmax(dim=1)
        m = mk[:, 0] > 0.5
        uniq = torch.unique(seg[m])
        uniq = uniq[uniq > 0]
        for cid in uniq:
            a = (pred == cid) & m
            b = (seg == cid) & m
            d = float(2.0 * (a & b).sum() / max(1, (a.sum() + b.sum()).item()))
            dices.append(d)
    return float(np.mean(dices)) if dices else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["25d", "3d"], required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split_file", default="splits/seed42_2025_ALL.json")
    ap.add_argument("--native_dir", default="data_hr/native_elx_org")
    ap.add_argument("--ts_dir", default="exp_v9_rank6/ts_masks")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.loads((ROOT / a.split_file).read_text(encoding="utf-8"))
    native_dir, ts_dir = ROOT / a.native_dir, ROOT / a.ts_dir
    out_dir = ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.mode == "25d":
        tr_ds = Teacher25DDataset(native_dir, ts_dir, split["train"], patch=384, augment=True)
        va_ds = Teacher25DDataset(native_dir, ts_dir, split["val"], patch=384, augment=False)
        net = AnatPerceptNet25D(num_classes=NUM_CLASSES, in_slices=3, pretrained=True).to(dev)
    else:
        tr_ds = Teacher3DDataset(native_dir, ts_dir, split["train"], pz=32, pxy=160, augment=True)
        va_ds = Teacher3DDataset(native_dir, ts_dir, split["val"], pz=32, pxy=160, augment=False)
        net = AnatPerceptNet3D(num_classes=NUM_CLASSES, base=20).to(dev)

    print(f"[Teacher {a.mode}] train={len(tr_ds)} val={len(va_ds)} classes={NUM_CLASSES} params={sum(p.numel() for p in net.parameters()):,}", flush=True)
    tr_dl = DataLoader(tr_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                       pin_memory=True, drop_last=True, persistent_workers=(a.num_workers > 0))
    va_dl = DataLoader(va_ds, batch_size=max(1, a.batch_size // 2), shuffle=False, num_workers=2)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=1e-5)

    it = iter(tr_dl)
    best_dice = -1.0
    t0 = time.perf_counter()
    loss_acc = 0.0

    for step in range(1, a.steps + 1):
        net.train()
        try:
            ct, seg, mk = next(it)
        except StopIteration:
            it = iter(tr_dl)
            ct, seg, mk = next(it)
        ct, seg, mk = ct.to(dev, non_blocking=True), seg.to(dev, non_blocking=True), mk.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            logits = net(ct)
            l_ce = F.cross_entropy(logits.float(), seg)
            l_d = dice_loss_multiclass(logits.float(), seg, mk)
            loss = 0.5 * l_ce + 0.5 * l_d
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        loss_acc += float(loss.item())

        if step % 200 == 0:
            print(f"  [{a.mode} {step}/{a.steps}] loss={loss_acc/200:.4f} lr={opt.param_groups[0]['lr']:.2e} ({time.perf_counter()-t0:.1f}s)", flush=True)
            loss_acc = 0.0

        if step % a.eval_every == 0 or step == a.steps:
            vd = eval_val_dice(net, va_dl, dev, is_3d=(a.mode == "3d"), n_batches=20)
            tag = ""
            if vd > best_dice:
                best_dice = vd
                torch.save({"model_state_dict": net.state_dict(), "num_classes": NUM_CLASSES, "step": step, "val_dice": vd, "mode": a.mode},
                           out_dir / "best.pt")
                tag = " *BEST*"
            print(f"  [EVAL {a.mode} {step}] val_patch_mDice={vd:.4f} (best={best_dice:.4f}){tag}", flush=True)

    (out_dir / "summary.json").write_text(json.dumps({"mode": a.mode, "steps": a.steps, "best_val_dice": best_dice, "elapsed_s": round(time.perf_counter()-t0, 1)}, indent=2), encoding="utf-8")
    print(f"[Teacher {a.mode} DONE] best_val_dice={best_dice:.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
