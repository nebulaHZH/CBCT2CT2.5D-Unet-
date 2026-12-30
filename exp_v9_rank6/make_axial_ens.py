#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_axial_ens.py — Build 50/50 ensemble of exp91_axial_anatft + exp92_saconvnext_axial."""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> None:
    subset = sys.argv[1] if len(sys.argv) > 1 else "val"
    split = json.loads((ROOT / "splits" / "seed42_2025_ALL.json").read_text(encoding="utf-8"))
    subjs = sorted(split[subset])
    d1 = ROOT / "exp_v9_rank6" / "checkpoints" / "exp91_axial_anatft" / f"{subset}_preds"
    d2 = ROOT / "exp_v9_rank6" / "checkpoints" / "exp92_saconvnext_axial" / f"{subset}_preds"
    out = ROOT / "exp_v9_rank6" / "checkpoints" / "exp92_ens_axial_5050" / f"{subset}_preds"
    out.mkdir(parents=True, exist_ok=True)
    for s in subjs:
        p1 = np.load(d1 / f"{s}.npy").astype(np.float32)
        p2 = np.load(d2 / f"{s}.npy").astype(np.float32)
        np.save(out / f"{s}.npy", (0.5 * p1 + 0.5 * p2).astype(np.float32))
    print(f"[ENS 50/50] Wrote {len(subjs)} {subset} volumes to {out}", flush=True)


if __name__ == "__main__":
    main()
