#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_v9_suite.py — Comprehensive local evaluation harness for exp_v9_rank6.

Scores any native prediction directory (`<subj>.npy` in HU) against GT CT on:
  1. Image metrics: MAE, MAE_std, PSNR, 3D MS-SSIM, MAE_inner, MAE_∇z,
     and 5-tissue breakdown (Air/Lung/Fat/Soft/Bone MAE & Bias).
  2. Official SynthRAD2025 OAR-level DVH proxies (using GT TotalSegmentator masks):
     - `oar_boundary_mae`: MAE inside 3 mm morphological boundary band of official organs
     - `oar_mean_hu_err`: mean |mean(sCT[organ]) - mean(GT[organ])| across present organs
     - `beam_wepl_err`: mean relative/HU line-integral error along X & Y rays (proton range proxy)
  3. Optional official TotalSegmentator mDice & HD95 (mm) via isolated `.venv_ts` subprocess.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "exp_v9_rank6") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v9_rank6"))

import numpy as np
from scipy import ndimage

from organ_vocab import CLASSES_TO_USE
from scripts.eval_native_protocol import (
    init_tissue_accum,
    load_native_case,
    score_native_case,
    summarize_native_results,
)


def compute_oar_and_wepl_proxies(
    pred_hu: np.ndarray,
    gt_hu: np.ndarray,
    mk_np: np.ndarray,
    gt_seg: np.ndarray,
    anat: str,
) -> dict[str, float]:
    mk = mk_np > 0.5
    diff = pred_hu - gt_hu
    abs_err = np.abs(diff)

    # 1. Official organ union + 3mm boundary band (~1 z-slice, 3 xy-pixels)
    cls_set = CLASSES_TO_USE[anat]
    oar_union = np.isin(gt_seg, cls_set) & mk
    if oar_union.any():
        struct = ndimage.generate_binary_structure(3, 1)
        # 3 mm in-plane (3 iters of 1mm), ~1 slice in z approximated by anisotropic dilation/erosion
        dil = ndimage.binary_dilation(oar_union, structure=np.ones((1, 5, 5), dtype=bool))
        ero = ndimage.binary_erosion(oar_union, structure=np.ones((1, 5, 5), dtype=bool))
        bnd = (dil & ~ero) & mk
        oar_bnd_mae = float(abs_err[bnd].mean()) if bnd.any() else float("nan")

        # 2. Per-organ mean HU error (direct DVH / stopping-power shift proxy)
        org_errs = []
        for c in cls_set:
            om = (gt_seg == c) & mk
            if int(om.sum()) >= 50:
                org_errs.append(float(abs(diff[om].mean())))
        oar_mean_hu_err = float(np.mean(org_errs)) if org_errs else float("nan")
    else:
        oar_bnd_mae = float("nan")
        oar_mean_hu_err = float("nan")

    # 3. Beam-WEPL line-integral error along X and Y rays through body (1 mm in-plane)
    # Approximate water-equivalent path difference (mm): sum(dHU / 1000.0) over rays >= 30 mm
    d_hu_m = np.where(mk, diff, 0.0)
    len_x = mk.sum(axis=2)
    wepl_x = np.abs(d_hu_m.sum(axis=2)) / 1000.0
    valid_x = len_x >= 30
    len_y = mk.sum(axis=1)
    wepl_y = np.abs(d_hu_m.sum(axis=1)) / 1000.0
    valid_y = len_y >= 30
    vals_wepl = []
    if valid_x.any():
        vals_wepl.append(wepl_x[valid_x])
    if valid_y.any():
        vals_wepl.append(wepl_y[valid_y])
    beam_wepl_mm = float(np.concatenate(vals_wepl).mean()) if vals_wepl else float("nan")

    return {
        "oar_bnd_mae_hu": oar_bnd_mae,
        "oar_mean_hu_err": oar_mean_hu_err,
        "beam_wepl_mm": beam_wepl_mm,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--subset", default="val", choices=["val", "test"])
    ap.add_argument("--split_file", default="splits/seed42_2025_ALL.json")
    ap.add_argument("--native_dir", default="data_hr/native_elx_org")
    ap.add_argument("--ts_masks_dir", default="exp_v9_rank6/ts_masks")
    ap.add_argument("--run_ts", type=int, default=1, help="Run TotalSegmentator mDice/HD95 via .venv_ts")
    ap.add_argument("--ts_cache_dir", default="", help="Optional cache dir for predicted TS masks")
    ap.add_argument("--compute_msssim", type=int, default=1)
    ap.add_argument("--out_json", required=True)
    a = ap.parse_args()

    t0 = time.perf_counter()
    split = json.loads((ROOT / a.split_file).read_text(encoding="utf-8"))
    subjects = sorted(split[a.subset])
    pred_dir = pathlib.Path(a.pred_dir)
    if not pred_dir.is_absolute():
        pred_dir = ROOT / pred_dir
    native_dir = ROOT / a.native_dir
    ts_masks_dir = ROOT / a.ts_masks_dir

    t_accum = init_tissue_accum()
    rows = []
    oar_rows = []
    for s in subjects:
        anat = s[1:3]
        pred_p = pred_dir / f"{s}.npy"
        if not pred_p.is_file():
            raise FileNotFoundError(f"Missing prediction: {pred_p}")
        cb_hu, gt_hu, mk_np = load_native_case(native_dir / "train" / anat / f"{s}.npy")
        pr_hu = np.load(pred_p).astype(np.float32)
        pr_hu = np.clip(np.nan_to_num(pr_hu, nan=-1024.0, posinf=3071.0, neginf=-1024.0), -1024.0, 3071.0)
        row = score_native_case(gt_hu, pr_hu, mk_np, s, anat, 0.0, t_accum, compute_msssim=bool(a.compute_msssim))
        rows.append(row)

        gt_seg_p = ts_masks_dir / anat / f"{s}.npz"
        if gt_seg_p.is_file():
            gt_seg = np.load(gt_seg_p)["seg"].astype(np.uint8)
            oar_m = compute_oar_and_wepl_proxies(pr_hu, gt_hu, mk_np, gt_seg, anat)
            oar_m["subj"] = s
            oar_m["anat"] = anat
            oar_rows.append(oar_m)

    summary = summarize_native_results(a.name, rows, t_accum)
    summary["name"] = a.name
    summary["subset"] = a.subset
    summary["pred_dir"] = str(pred_dir)

    if oar_rows:
        def _mean_std(sub, k):
            vs = [r[k] for r in sub if not np.isnan(r[k])]
            return {"mean": float(np.mean(vs)), "std": float(np.std(vs)), "n": len(vs)} if vs else {"mean": float("nan"), "std": float("nan"), "n": 0}
        summary["oar_proxies"] = {
            "oar_bnd_mae_hu": _mean_std(oar_rows, "oar_bnd_mae_hu"),
            "oar_mean_hu_err": _mean_std(oar_rows, "oar_mean_hu_err"),
            "beam_wepl_mm": _mean_std(oar_rows, "beam_wepl_mm"),
            "by_anatomy": {
                an: {
                    "oar_bnd_mae_hu": _mean_std([r for r in oar_rows if r["anat"] == an], "oar_bnd_mae_hu"),
                    "oar_mean_hu_err": _mean_std([r for r in oar_rows if r["anat"] == an], "oar_mean_hu_err"),
                    "beam_wepl_mm": _mean_std([r for r in oar_rows if r["anat"] == an], "beam_wepl_mm"),
                }
                for an in ("AB", "HN", "TH")
            },
        }

    if a.run_ts:
        ts_py = ROOT / ".venv_ts" / "Scripts" / "python.exe"
        if not ts_py.is_file():
            raise RuntimeError(f"Missing .venv_ts python: {ts_py}")
        with tempfile.TemporaryDirectory(prefix="v9_eval_") as td:
            sub_j = pathlib.Path(td) / "subjs.json"
            out_ts = pathlib.Path(td) / "ts_out.json"
            sub_j.write_text(json.dumps(subjects), encoding="utf-8")
            cmd = [
                str(ts_py),
                str(ROOT / "exp_v9_rank6" / "eval_ts_worker.py"),
                "--pred_dir", str(pred_dir),
                "--subjects_json", str(sub_j),
                "--native_dir", a.native_dir,
                "--ts_masks_dir", a.ts_masks_dir,
                "--out_json", str(out_ts),
                "--fast", "1",
            ]
            if a.ts_cache_dir:
                cmd.extend(["--cache_seg_dir", str(ROOT / a.ts_cache_dir)])
            print(f"[eval_v9_suite] Running TotalSegmentator eval on {len(subjects)} {a.subset} cases...", flush=True)
            subprocess.run(cmd, check=True)
            summary["totalsegmentator"] = json.loads(out_ts.read_text(encoding="utf-8"))

    summary["eval_elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_p = pathlib.Path(a.out_json)
    if not out_p.is_absolute():
        out_p = ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ov = summary["overall"]
    ts_str = ""
    if "totalsegmentator" in summary:
        ts_ov = summary["totalsegmentator"]["overall"]
        ts_str = f" | mDice={ts_ov['mdice']['mean']:.4f} HD95={ts_ov['hd95_mm']['mean']:.2f}mm"
    oar_str = ""
    if "oar_proxies" in summary:
        op = summary["oar_proxies"]
        oar_str = (
            f" | OAR_bnd={op['oar_bnd_mae_hu']['mean']:.2f} "
            f"OAR_mean={op['oar_mean_hu_err']['mean']:.2f} "
            f"WEPL={op['beam_wepl_mm']['mean']:.2f}mm"
        )
    print(
        f"[EVAL {a.name} | {a.subset} n={len(subjects)}] "
        f"MAE={ov['mae_hu']['mean']:.3f}±{ov['mae_hu']['std']:.2f} "
        f"PSNR={ov['psnr_body']['mean']:.3f} "
        f"MS-SSIM={ov['ms_ssim']['mean']:.4f} "
        f"Zgrad={ov['z_grad_mae_hu']['mean']:.2f} "
        f"Bone={summary['by_tissue']['bone']['mae']:.2f}({summary['by_tissue']['bone']['bias']:+.1f}) "
        f"Soft={summary['by_tissue']['soft']['mae']:.2f}({summary['by_tissue']['soft']['bias']:+.1f})"
        f"{oar_str}{ts_str} ({summary['eval_elapsed_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
