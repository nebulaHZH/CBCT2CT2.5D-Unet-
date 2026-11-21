#!/usr/bin/env python3
"""make_split.py — 生成可复现的三分划分（train / val / test）。

为什么要它
----------
旧的训练脚本用 `random_split(..., [288, 72])` 得到 288 训练 / 72 验证，
然后**在这 72 例上选 best.pt，又在这 72 例上报告最终指标**——这是典型的
选择性偏差，审稿人会直接打回。

本脚本把旧的 72 例验证集再一分为二：
    val  (36 例) —— 只用于选模型 / 早停
    test (36 例) —— 只在最后报告一次

关键点：train 与旧的 288 例**完全相同**。这样旧的 256 checkpoint（在旧 72 例
上都没见过）依然可以在新的 test 36 例上被合法评估，128 与 256 也就在完全
相同的训练数据上可比。

用法：
    python scripts/make_split.py \
        --cache_dir ../CBCT2CT_2.5D/data/real_cache256 \
        --n_slices 5 --out splits/seed42_288_36_36.json
"""
from __future__ import annotations

import argparse
import json
import pathlib

import torch
from torch.utils.data import random_split

ANATOMIES = ("BRAIN", "PELVIS")


def gather_files(cache_dir: str, n_slices: int) -> list[pathlib.Path]:
    """复现 CachedVolDataset 的文件顺序：逐解剖 glob 后统一 sorted。"""
    root = pathlib.Path(cache_dir) / "train" / f"n{n_slices}"
    files: list[pathlib.Path] = []
    for anat in ANATOMIES:
        d = root / anat
        if not d.is_dir():
            raise FileNotFoundError(d)
        files.extend(sorted(d.glob("*.pt")))
    return sorted(set(files))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--n_slices", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_ratio_of_old_val", type=float, default=0.5,
                    help="旧的 72 例验证集里，一半给 val，一半给 test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    files = gather_files(a.cache_dir, a.n_slices)
    n = len(files)
    if n != 360:
        print(f"[warn] 期望 360 例，实际 {n} 例")

    # ---- 1) 复现旧划分：identical to train_unet.build_loaders ----
    n_val_old = int(n * 0.2)
    n_train_old = n - n_val_old
    gen = torch.Generator().manual_seed(a.seed)
    tr_sub, va_sub = random_split(range(n), [n_train_old, n_val_old], generator=gen)
    old_train = sorted(int(i) for i in tr_sub.indices)
    old_val = sorted(int(i) for i in va_sub.indices)

    # ---- 2) 把 old_val 按解剖对半切成 val / test ----
    by_anat: dict[str, list[int]] = {k: [] for k in ANATOMIES}
    for i in old_val:
        by_anat[files[i].parent.name].append(i)

    val_idx: list[int] = []
    test_idx: list[int] = []
    g = torch.Generator().manual_seed(a.seed + 1)
    for anat in ANATOMIES:
        idx = by_anat[anat]
        perm = torch.randperm(len(idx), generator=g).tolist()
        shuffled = [idx[p] for p in perm]
        n_val = int(round(len(shuffled) * a.val_ratio_of_old_val))
        val_idx.extend(shuffled[:n_val])
        test_idx.extend(shuffled[n_val:])

    split = {
        "seed": a.seed,
        "n_slices": a.n_slices,
        "train": [files[i].stem for i in old_train],
        "val": [files[i].stem for i in sorted(val_idx)],
        "test": [files[i].stem for i in sorted(test_idx)],
        "anatomy": {files[i].stem: files[i].parent.name for i in range(n)},
    }

    # ---- 3) 自检 ----
    assert set(old_train) | set(old_val) == set(range(n))
    assert not (set(old_train) & set(old_val))
    all_ids = split["train"] + split["val"] + split["test"]
    assert len(all_ids) == n, (len(all_ids), n)
    assert len(set(all_ids)) == n, "划分存在重叠"
    assert set(split["val"]) | set(split["test"]) == {files[i].stem for i in old_val}

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=2), encoding="utf-8")

    print(f"[split] 总 {n} 例 -> train {len(split['train'])} / "
          f"val {len(split['val'])} / test {len(split['test'])}")
    for k in ("train", "val", "test"):
        cnt = {an: sum(1 for s in split[k] if split["anatomy"][s] == an) for an in ANATOMIES}
        print(f"  {k:5s}: {cnt}")
    # 供人工交叉核对：旧 val 是否 == 新 val ∪ 新 test
    print(f"[check] 旧 val(seed {a.seed}, 72) 完整覆盖: "
          f"{set(split['val']) | set(split['test']) == {files[i].stem for i in old_val}}")
    print(f"[write] {out}")


if __name__ == "__main__":
    main()
