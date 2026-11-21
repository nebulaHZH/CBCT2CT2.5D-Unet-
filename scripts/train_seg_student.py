# -*- coding: utf-8 -*-
"""train_seg_student.py ??TotalSegmentator  2D ?
ache256_org ?GT CT5  2 ?+ cache_ts ?heckpoints/seg_student/best.pt AFP ?"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models.seg_student import SegStudent
from scripts.volume_infer import HU_MIN, HU_RANGE

BASE = pathlib.Path(r"D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2")
CACHE = BASE / "cache256_org" / "train" / "n5"
TS = BASE / "cache_ts"


class SliceSegDataset(Dataset):
    def __init__(self, anatomy: str, take: int | None = None):
        self.items = []
        seg_dir = TS / anatomy
        for p in sorted(seg_dir.glob("*.npy")):
            ct = CACHE / anatomy / f"{p.stem}.npy"
            if ct.exists():
                self.items.append((ct, p))
        if take:
            self.items = self.items[:take]
        if not self.items:
            raise RuntimeError("no paired data for " + anatomy + " (need cache_ts)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ct_p, seg_p = self.items[i]
        z = np.load(ct_p)
        ct = z[1].astype(np.float32)
        seg = np.load(seg_p)
        d = ct.shape[0]
        sl = np.random.randint(0, d)
        x = (ct[sl].clip(HU_MIN, HU_MIN + HU_RANGE) - HU_MIN) / HU_RANGE
        return torch.from_numpy(x[None]), torch.from_numpy(seg[sl].astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anatomy", default="AB")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n_classes", type=int, default=8)
    ap.add_argument("--out", default="checkpoints/seg_student")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = SliceSegDataset(a.anatomy)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=4,
                    drop_last=True, persistent_workers=True)
    # TotalSegmentator label ids start at 1 and the max id can equal the class count,
    # so derive n_classes from the data instead of trusting --n_classes.
    max_lbl = 0
    for _, seg_p in ds.items[:  min(10, len(ds.items))]:
        max_lbl = max(max_lbl, int(np.load(seg_p).max()))
    n_classes = max(int(a.n_classes), max_lbl + 1)
    print(f"[data] {len(ds)} cases, batch {a.batch_size}, max label {max_lbl} -> n_classes={n_classes}")

    net = SegStudent(in_channels=1, n_classes=n_classes).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    it = iter(dl)
    net.train()
    best = 9e9
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for step in range(1, a.steps + 1):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl)
            x, y = next(it)
        x, y = x.to(dev), y.to(dev)
        logits = net(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step % 200 == 0:
            with torch.no_grad():
                pred = logits.argmax(1)
                acc = float((pred == y).float().mean())
            print(f"[{step}/{a.steps}] loss {float(loss):.4f}  acc {acc:.4f}", flush=True)
            if float(loss) < best:
                best = float(loss)
                torch.save({"model_state_dict": net.state_dict(), "n_classes": n_classes},
                           str(out / "best.pt"))
    torch.save({"model_state_dict": net.state_dict(), "n_classes": n_classes},
               str(out / "latest.pt"))
    print("done")


if __name__ == "__main__":
    main()
