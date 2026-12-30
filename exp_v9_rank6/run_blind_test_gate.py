#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_blind_test_gate.py — One-shot Blind Test (n=78) inference for the 6-view
heterogeneous v9 stack + already-trained (Val-only!) 5-fold AnatGate-3DRefiner.

Zero retraining on test! Skips any model whose `test_preds/` already has all 78 `.npy` files.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "exp_v9_rank6") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v9_rank6"))

import numpy as np
import torch

from models.unetpp_enhanced import build_enhanced_model
from sa_convnext_25d import SAConvNeXtUNetPP
from scripts.eval_native_protocol import init_tissue_accum, score_native_case, summarize_native_results
from train_anatgate_3d_refiner import AnatGate3DRefiner, _load_bundle, predict_refiner
from train_hr_25d_ortho_v9 import eval_ortho_split
from train_hr_25d_v9 import eval_axial_split

VIEW_SPECS = [
    ("exp91_axial_anatft", "axial", "seresnext"),
    ("exp91_coronal_anatft", "coronal", "seresnext"),
    ("exp91_sagittal_anatft", "sagittal", "seresnext"),
    ("exp92_saconvnext_axial", "axial", "sa_convnext"),
    ("exp94_saconvnext_coronal", "coronal", "sa_convnext"),
    ("exp94_saconvnext_sagittal", "sagittal", "sa_convnext"),
]


def _load_view_net(name: str, plane: str, arch: str, dev: torch.device):
    ckpt_p = ROOT / "exp_v9_rank6" / "checkpoints" / name / "best_mae.pt"
    ck = torch.load(ckpt_p, map_location=dev, weights_only=False)
    if arch == "seresnext":
        cfg = {
            "view": plane, "backbone": "seresnext50_32x4d", "in_channels": 10, "out_channels": 3, "n_windows": 2,
            "deep_sup": True, "keep_bn": True, "use_scife": True, "use_motion_gate": True,
            "use_dec_res": True, "use_fft_bottleneck": True, "pretrained": False,
        }
        net = build_enhanced_model(cfg, device=dev)
    else:
        net = SAConvNeXtUNetPP(in_channels=10, out_channels=3, n_windows=2, pretrained=False, deep_sup=True).to(dev)
    net.load_state_dict(ck["model_state_dict"], strict=True)
    net.eval()
    return net


def _has_all(pred_dir: pathlib.Path, subjs: list[str]) -> bool:
    return pred_dir.is_dir() and all((pred_dir / f"{s}.npy").is_file() for s in subjs)


def main() -> None:
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.loads((ROOT / "splits" / "seed42_2025_ALL.json").read_text(encoding="utf-8"))
    test_subjs = sorted(split["test"])
    native_dir = ROOT / "data_hr" / "native_elx_org"
    ts_dir = ROOT / "exp_v9_rank6" / "ts_masks"

    for name, plane, arch in VIEW_SPECS:
        out_dir = ROOT / "exp_v9_rank6" / "checkpoints" / name
        pred_dir = out_dir / "test_preds"
        if _has_all(pred_dir, test_subjs):
            print(f"[SKIP] {name} test_preds already complete ({len(test_subjs)} files)", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"[TEST INFER] {name} (plane={plane}, arch={arch}) ...", flush=True)
        net = _load_view_net(name, plane, arch, dev)
        if plane == "axial":
            ev = eval_axial_split(net, native_dir, test_subjs, dev, compute_msssim=True, save_preds_dir=pred_dir, ts_masks_dir=ts_dir)
        else:
            ev = eval_ortho_split(net, plane, native_dir, test_subjs, dev, slice_stride=1, compute_msssim=True, save_preds_dir=pred_dir, ts_masks_dir=ts_dir)
        (out_dir / "test_eval.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
        print(
            f"[TEST DONE] {name} MAE={ev['overall']['mae_hu']['mean']:.3f} "
            f"PSNR={ev['overall']['psnr_body']['mean']:.3f} MS-SSIM={ev['overall']['ms_ssim']['mean']:.4f} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Now run frozen Val-only 5-fold AnatGate-3DRefiner ensemble on 78 blind test cases
    ref_dir = ROOT / "exp_v9_rank6" / "checkpoints" / "exp94_anatgate_6view"
    ref_pred_dir = ref_dir / "test_preds"
    if _has_all(ref_pred_dir, test_subjs):
        print(f"[SKIP] exp94_anatgate_6view test_preds already complete", flush=True)
        return

    ref_pred_dir.mkdir(parents=True, exist_ok=True)
    view_dirs = [ROOT / "exp_v9_rank6" / "checkpoints" / name for name, _, _ in VIEW_SPECS]
    nets = []
    for f_idx in range(5):
        ck = torch.load(ref_dir / f"fold{f_idx}_best.pt", map_location=dev, weights_only=False)
        bnet = AnatGate3DRefiner(
            n_views=int(ck["n_views"]),
            w_init=ck["w_init"],
            w_init_by_anat=ck["w_init_by_anat"],
        ).to(dev)
        bnet.load_state_dict(ck["model_state_dict"], strict=True)
        bnet.eval()
        nets.append(bnet)

    print(f"[TEST INFER] exp94_anatgate_6view (5-fold Val-only ensemble, zero test leakage) ...", flush=True)
    t0 = time.perf_counter()
    te_accum = init_tissue_accum()
    te_rows = []
    for idx, s in enumerate(test_subjs, 1):
        c = _load_bundle(native_dir, ts_dir, view_dirs, "test_preds", s)
        pr = predict_refiner(nets, c, dev, tta=True)
        np.save(ref_pred_dir / f"{s}.npy", pr.astype(np.float32))
        te_rows.append(score_native_case(c["gt_hu"], pr, c["mk_np"], s, c["anat"], 0.0, te_accum, compute_msssim=True))
        if idx % 20 == 0 or idx == len(test_subjs):
            print(f"  [refiner test {idx}/{len(test_subjs)}] running MAE={np.mean([r['mae_hu'] for r in te_rows]):.3f}", flush=True)

    te_sum = summarize_native_results("exp94_anatgate_6view_test", te_rows, te_accum)
    (ref_dir / "test_eval.json").write_text(json.dumps(te_sum, indent=2), encoding="utf-8")
    tov = te_sum["overall"]
    print(
        f"[BLIND TEST GATE INFER DONE] MAE={tov['mae_hu']['mean']:.3f}±{tov['mae_hu']['std']:.2f} "
        f"PSNR={tov['psnr_body']['mean']:.3f} MS-SSIM={tov['ms_ssim']['mean']:.4f} "
        f"Zgrad={tov['z_grad_mae_hu']['mean']:.2f} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
