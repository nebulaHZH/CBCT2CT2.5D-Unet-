#!/usr/bin/env python3
"""make_folds.py — 把固定 split 的 train 部分切成 K 折，用于 K 折集成。

test 完全不动（保证与单模型结果可比），val 取当前折的 held-out 部分，
train 取其余 K-1 折。

用法：
    python scripts/make_folds.py --split_file splits/seed42_2025_AB.json --k 5 \
        --out_dir splits/folds_AB

产出：splits/folds_AB/fold0.json ... fold4.json
"""
from __future__ import annotations

import argparse
import json
import pathlib

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()

    base = json.loads(pathlib.Path(a.split_file).read_text(encoding="utf-8"))
    train = list(base["train"])
    test = list(base["test"])
    anatomy = base.get("anatomy", {})

    g = torch.Generator().manual_seed(a.seed)
    perm = torch.randperm(len(train), generator=g).tolist()
    train = [train[i] for i in perm]

    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(a.k):
        val = train[k::a.k]
        tr = [s for i, s in enumerate(train) if i % a.k != k]
        split = {"seed": a.seed, "fold": k, "k": a.k,
                 "train": tr, "val": val, "test": test, "anatomy": anatomy}
        p = out / f"fold{k}.json"
        p.write_text(json.dumps(split, indent=2), encoding="utf-8")
        print(f"[fold{k}] train {len(tr)} / val {len(val)} / test {len(test)} -> {p}")

    # 自检：每例在 train 与其对应 fold 的 val 中恰好各出现一次
    seen = {}
    for k in range(a.k):
        s = json.loads((out / f"fold{k}.json").read_text(encoding="utf-8"))
        for x in s["val"]:
            seen[x] = seen.get(x, 0) + 1
    bad = [x for x, c in seen.items() if c != 1]
    assert not bad, f"fold 覆盖不完整: {bad[:5]}"
    assert set(seen) == set(base["train"]), "折划分与原始 train 不一致"
    print(f"[ok] {len(seen)} 例全部覆盖一次，test 未改动（{len(test)} 例）")


if __name__ == "__main__":
    main()
