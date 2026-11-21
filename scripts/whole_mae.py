#!/usr/bin/env python3
"""whole_mae.py — 计算全卷（掩膜后）MAE，用于和论文的 MAE 口径对照。"""
import pathlib

import numpy as np

HU_MIN, HU_MAX = -1024.0, 3071.0


def main() -> None:
    import sys
    dirs = [(d.split("=")[0], d.split("=")[1]) for d in sys.argv[1:]] or [
        ("as-is", "eval_results/FULL72_D"),
        ("calibrated", "eval_results/FULL72_D_cal"),
    ]
    for tag, d in dirs:
        v = pathlib.Path(d) / "volumes"
        whole, body = {}, {}
        for f in sorted(v.glob("*_sct.npy")):
            n = f.name[: -len("_sct.npy")]
            s = np.load(f).astype(np.float64)
            g = np.load(v / f"{n}_gt.npy").astype(np.float64)
            m = np.load(v / f"{n}_mask.npy") > 0
            anat = "BRAIN" if n.startswith("2B") else "PELVIS"
            whole.setdefault(anat, []).append(
                float(np.abs(np.clip(s, HU_MIN, HU_MAX) - np.clip(g, HU_MIN, HU_MAX)).mean()))
            body.setdefault(anat, []).append(float(np.abs(s[m] - g[m]).mean()))
        for a in ("BRAIN", "PELVIS"):
            print(f"  {tag:11s} {a:7s} whole-image MAE = {np.mean(whole[a]):6.1f} HU"
                  f"   (body {np.mean(body[a]):6.1f} HU, n={len(whole[a])})")


if __name__ == "__main__":
    main()
