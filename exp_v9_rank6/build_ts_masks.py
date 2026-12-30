#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_ts_masks.py — Generate native 1x1x3 mm TotalSegmentator GT organ masks.

Runs inside `.venv_ts` (isolated from main `.venv`).
Saves compressed uint8 `.npz` masks matching `data_hr/native_elx_org/train/<anat>/<subj>.npy`
shape `(D, H, W)` exactly, with `TOTALSEG_HOME_DIR` pinned inside `exp_v9_rank6/ts_home`.
Resumable: skips any existing `.npz`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
TS_HOME = ROOT / "exp_v9_rank6" / "ts_home"
TS_HOME.mkdir(parents=True, exist_ok=True)
os.environ["TOTALSEG_HOME_DIR"] = str(TS_HOME)

import numpy as np
import SimpleITK as sitk
from totalsegmentator.python_api import totalsegmentator


def get_spacing_zyx(native_dir: pathlib.Path, anat: str, subj: str) -> tuple[float, float, float]:
    mp = native_dir / "meta" / anat / f"{subj}.json"
    if mp.is_file():
        m = json.loads(mp.read_text(encoding="utf-8"))
        sp = m.get("spacing")
        if sp and len(sp) == 3:
            # SimpleITK meta spacing is (sx, sy, sz)
            return (float(sp[0]), float(sp[1]), float(sp[2]))
    return (1.0, 1.0, 3.0)


def run_subject(
    subj: str,
    native_dir: pathlib.Path,
    out_dir: pathlib.Path,
    tmp_dir: pathlib.Path,
    fast: bool = True,
) -> tuple[bool, int, float]:
    anat = subj[1:3]
    out_p = out_dir / anat / f"{subj}.npz"
    if out_p.is_file() and out_p.stat().st_size > 100:
        return True, -1, 0.0

    npy_p = native_dir / "train" / anat / f"{subj}.npy"
    if not npy_p.is_file():
        print(f"[SKIP] Missing {npy_p}", flush=True)
        return False, 0, 0.0

    t0 = time.perf_counter()
    arr = np.load(npy_p)  # (3, D, H, W): [cbct, ct, mask]
    ct_hu = arr[1].astype(np.float32)
    mk = arr[2] > 0
    # Outside body mask fill air (-1024 HU) matching official evaluation domain
    ct_masked = np.where(mk, np.clip(ct_hu, -1024.0, 3071.0), -1024.0).astype(np.float32)
    sx, sy, sz = get_spacing_zyx(native_dir, anat, subj)

    img = sitk.GetImageFromArray(ct_masked)
    img.SetSpacing((sx, sy, sz))

    nii_in = tmp_dir / f"{subj}_ct.nii.gz"
    nii_out = tmp_dir / f"{subj}_seg.nii.gz"
    sitk.WriteImage(img, str(nii_in))

    try:
        totalsegmentator(
            str(nii_in),
            str(nii_out),
            ml=True,
            task="total",
            fast=fast,
            device="gpu",
            quiet=True,
            nr_thr_resamp=1,
            nr_thr_saving=1,
        )
        seg_img = sitk.ReadImage(str(nii_out))
        if seg_img.GetSize() != img.GetSize():
            seg_img = sitk.Resample(
                seg_img, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
            )
        seg_np = sitk.GetArrayFromImage(seg_img).astype(np.uint8)
        seg_np[~mk] = 0
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = out_p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, seg=seg_np)
        tmp_npz.replace(out_p)
        n_cls = int(np.unique(seg_np).size - 1)
        return True, n_cls, time.perf_counter() - t0
    finally:
        for p in (nii_in, nii_out):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_file", default="splits/seed42_2025_ALL.json")
    ap.add_argument("--native_dir", default="data_hr/native_elx_org")
    ap.add_argument("--out_dir", default="exp_v9_rank6/ts_masks")
    ap.add_argument("--subset", default="val,test", help="Comma-separated: train,val,test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fast", type=int, default=1)
    a = ap.parse_args()

    split = json.loads((ROOT / a.split_file).read_text(encoding="utf-8"))
    native_dir = ROOT / a.native_dir
    out_dir = ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    subjs: list[str] = []
    for k in [x.strip() for x in a.subset.split(",") if x.strip()]:
        subjs.extend(sorted(split.get(k, [])))
    if a.limit > 0:
        subjs = subjs[: a.limit]

    print(f"[TS_MASKS] subset={a.subset} total={len(subjs)} fast={bool(a.fast)} ts_home={TS_HOME}", flush=True)
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="ts_v9_"))
    ok = skip = fail = 0
    t_start = time.perf_counter()
    for i, s in enumerate(subjs, 1):
        try:
            succ, n_cls, dt = run_subject(s, native_dir, out_dir, tmp_dir, fast=bool(a.fast))
            if succ:
                if n_cls == -1:
                    skip += 1
                else:
                    ok += 1
                    if ok <= 5 or ok % 15 == 0 or i == len(subjs):
                        print(f"  [{i}/{len(subjs)}] OK {s} organs={n_cls} dt={dt:.1f}s (done={ok}, skip={skip}, fail={fail})", flush=True)
            else:
                fail += 1
        except Exception as exc:
            fail += 1
            print(f"  [{i}/{len(subjs)}] FAIL {s}: {exc}", flush=True)

    print(f"[TS_MASKS] FINISHED ok={ok} skip={skip} fail={fail} elapsed={time.perf_counter() - t_start:.1f}s", flush=True)
    if fail > 0 and ok == 0 and skip == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
