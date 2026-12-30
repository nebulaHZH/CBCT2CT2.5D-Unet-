#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_ts_worker.py — Run inside `.venv_ts` to compute exact SynthRAD2025 official
TotalSegmentator mDice & HD95 (mm) against cached native GT organ masks.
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

if str(ROOT / "exp_v9_rank6") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v9_rank6"))

import numpy as np
from scipy import ndimage

from organ_vocab import CLASSES_TO_USE


def dice_3d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = int(a.sum()), int(b.sum())
    if na + nb == 0:
        return float("nan")
    return float(2.0 * np.logical_and(a, b).sum() / (na + nb))


def surface_3d(mask: np.ndarray) -> np.ndarray:
    er = ndimage.binary_erosion(mask, ndimage.generate_binary_structure(3, 1), border_value=0)
    return mask & ~er


def hd95_3d(a: np.ndarray, b: np.ndarray, spacing_zyx: tuple[float, float, float]) -> float:
    # Tight union bounding-box crop (+1 voxel padding) makes EDT 10-25x faster with mathematically identical HD95
    u = a | b
    if not u.any():
        return float("nan")
    coords = np.nonzero(u)
    D, H, W = a.shape
    z0, z1 = max(0, int(coords[0].min()) - 1), min(D, int(coords[0].max()) + 2)
    y0, y1 = max(0, int(coords[1].min()) - 1), min(H, int(coords[1].max()) + 2)
    x0, x1 = max(0, int(coords[2].min()) - 1), min(W, int(coords[2].max()) + 2)
    ac = a[z0:z1, y0:y1, x0:x1]
    bc = b[z0:z1, y0:y1, x0:x1]
    sa, sb = surface_3d(ac), surface_3d(bc)
    if not sa.any() or not sb.any():
        return float("nan")
    da = ndimage.distance_transform_edt(~sa, sampling=spacing_zyx)
    db = ndimage.distance_transform_edt(~sb, sampling=spacing_zyx)
    d1 = da[sb]
    d2 = db[sa]
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def get_spacing_xyz(native_dir: pathlib.Path, anat: str, subj: str) -> tuple[float, float, float]:
    mp = native_dir / "meta" / anat / f"{subj}.json"
    if mp.is_file():
        m = json.loads(mp.read_text(encoding="utf-8"))
        sp = m.get("spacing")
        if sp and len(sp) == 3:
            return (float(sp[0]), float(sp[1]), float(sp[2]))
    return (1.0, 1.0, 3.0)


def main() -> None:
    import SimpleITK as sitk
    from totalsegmentator.python_api import totalsegmentator

    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True, help="Directory containing <subj>.npy predicted HU volumes")
    ap.add_argument("--subjects_json", required=True, help="JSON list of subject IDs to score")
    ap.add_argument("--native_dir", default="data_hr/native_elx_org")
    ap.add_argument("--ts_masks_dir", default="exp_v9_rank6/ts_masks")
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--fast", type=int, default=1)
    ap.add_argument("--cache_seg_dir", default="", help="Optional cache dir for predicted seg masks")
    a = ap.parse_args()

    pred_dir = pathlib.Path(a.pred_dir)
    native_dir = ROOT / a.native_dir
    ts_masks_dir = ROOT / a.ts_masks_dir
    subjects = json.loads(pathlib.Path(a.subjects_json).read_text(encoding="utf-8"))
    cache_dir = pathlib.Path(a.cache_seg_dir) if a.cache_seg_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="ts_eval_"))
    rows = []
    t0_all = time.perf_counter()

    for idx, subj in enumerate(subjects, 1):
        anat = subj[1:3]
        pred_p = pred_dir / f"{subj}.npy"
        gt_seg_p = ts_masks_dir / anat / f"{subj}.npz"
        nat_p = native_dir / "train" / anat / f"{subj}.npy"
        if not (pred_p.is_file() and gt_seg_p.is_file() and nat_p.is_file()):
            print(f"[SKIP] {subj} missing files", flush=True)
            continue

        t0 = time.perf_counter()
        nat = np.load(nat_p)
        mk = nat[2] > 0
        pred_hu = np.load(pred_p).astype(np.float32)
        pred_hu = np.where(mk, np.clip(np.nan_to_num(pred_hu, nan=-1024.0), -1024.0, 3071.0), -1024.0).astype(np.float32)
        gt_seg = np.load(gt_seg_p)["seg"].astype(np.uint8)
        sx, sy, sz = get_spacing_xyz(native_dir, anat, subj)
        sp_zyx = (sz, sy, sx)

        cached_p = (cache_dir / f"{subj}.npz") if cache_dir else None
        if cached_p and cached_p.is_file():
            pred_seg = np.load(cached_p)["seg"].astype(np.uint8)
        else:
            img = sitk.GetImageFromArray(pred_hu)
            img.SetSpacing((sx, sy, sz))
            nii_in = tmp_dir / f"{subj}_sct.nii.gz"
            nii_out = tmp_dir / f"{subj}_seg.nii.gz"
            sitk.WriteImage(img, str(nii_in))
            try:
                totalsegmentator(
                    str(nii_in),
                    str(nii_out),
                    ml=True,
                    task="total",
                    fast=bool(a.fast),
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
                pred_seg = sitk.GetArrayFromImage(seg_img).astype(np.uint8)
                pred_seg[~mk] = 0
                if cached_p:
                    tmp_c = cached_p.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp_c, seg=pred_seg)
                    tmp_c.replace(cached_p)
            finally:
                for p in (nii_in, nii_out):
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass

        ds_list, hs_list = [], []
        for c in CLASSES_TO_USE[anat]:
            m_gt = (gt_seg == c) & mk
            if not m_gt.any():
                continue
            m_pr = (pred_seg == c) & mk
            d = dice_3d(m_pr, m_gt)
            if not np.isnan(d):
                ds_list.append(d)
            if m_pr.any():
                h = hd95_3d(m_pr, m_gt, sp_zyx)
                if not np.isnan(h):
                    hs_list.append(h)

        row = {
            "subj": subj,
            "anat": anat,
            "mdice": float(np.mean(ds_list)) if ds_list else float("nan"),
            "hd95_mm": float(np.mean(hs_list)) if hs_list else float("nan"),
            "n_struct": len(ds_list),
            "dt_s": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        if idx <= 3 or idx % 15 == 0 or idx == len(subjects):
            print(f"  [TS_EVAL {idx}/{len(subjects)}] {subj} dice={row['mdice']:.4f} hd95={row['hd95_mm']:.2f}mm ({row['dt_s']}s)", flush=True)

    def _agg(sub_rows, key):
        vals = [r[key] for r in sub_rows if not np.isnan(r[key])]
        if not vals:
            return {"mean": float("nan"), "std": float("nan"), "n": 0}
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}

    summary = {
        "n_cases": len(rows),
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "overall": {
            "mdice": _agg(rows, "mdice"),
            "hd95_mm": _agg(rows, "hd95_mm"),
        },
        "by_anatomy": {
            anat: {
                "mdice": _agg([r for r in rows if r["anat"] == anat], "mdice"),
                "hd95_mm": _agg([r for r in rows if r["anat"] == anat], "hd95_mm"),
            }
            for anat in ("AB", "HN", "TH")
        },
        "per_case": rows,
    }
    out_p = pathlib.Path(a.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[TS_EVAL DONE] n={len(rows)} mDice={summary['overall']['mdice']['mean']:.4f} "
        f"HD95={summary['overall']['hd95_mm']['mean']:.3f}mm ({summary['elapsed_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
