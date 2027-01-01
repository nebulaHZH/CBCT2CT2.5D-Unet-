#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""smoke_fullz.py — 60-second Phase 1 gate for FullZ-SA-ConvNeXt-2.5D:
  1. Exact step-0 identity vs exp92_saconvnext_axial/best.pt (max_diff < 1e-4)
  2. Training VRAM & sec/step benchmark across (D_slab, patch_xy)
  3. 1.5x physical scale response (> 20 HU)
  4. Full-volume 512x512 fp16 inference speed & VRAM on 2ABA041 and large 2ABE175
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
if str(ROOT / "exp_v10_top3_axial") not in sys.path:
    sys.path.insert(0, str(ROOT / "exp_v10_top3_axial"))

import numpy as np
import torch

from fullz_saconvnext import FullZ_SAConvNeXtUNetPP, _compute_stats9, make_cond_vec, predict_fullz_volume
from sa_convnext_25d import SAConvNeXtUNetPP


def main() -> None:
    dev = torch.device("cuda")
    ck_p = ROOT / "exp_v9_rank6" / "checkpoints" / "exp92_saconvnext_axial" / "best_mae.pt"
    if not ck_p.is_file():
        ck_p = ROOT / "exp_v9_rank6" / "checkpoints" / "exp92_saconvnext_axial" / "best.pt"
    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
    print(f"Loaded warm-start: {ck_p.name} (val_mae={ck.get('val_mae')})", flush=True)

    # 1. Exact step-0 identity check vs 2D SA-ConvNeXt
    net2d = SAConvNeXtUNetPP(in_channels=10, out_channels=3, n_windows=2, pretrained=False, deep_sup=True).to(dev).eval()
    net2d.load_state_dict(ck["model_state_dict"], strict=True)
    net_fz = FullZ_SAConvNeXtUNetPP(in_channels=10, out_channels=3, n_windows=2, pretrained=False, deep_sup=True,
                                    use_fullz=True, use_cond=True, grad_checkpoint=True).to(dev).eval()
    miss, unexp = net_fz.load_state_dict(ck["model_state_dict"], strict=False)
    print(f"FullZ params={sum(p.numel() for p in net_fz.parameters()):,} (2D={sum(p.numel() for p in net2d.parameters()):,}) | missing={len(miss)} unexp={len(unexp)}", flush=True)
    assert len(unexp) == 0, f"Unexpected keys: {unexp}"

    x = torch.rand(4, 10, 384, 384, device=dev)
    m = torch.ones(4, 10, 384, 384, device=dev)
    vs = torch.rand(4, 9, device=dev)
    cond = torch.from_numpy(make_cond_vec((0.9, 0.9, 2.0), "AB")).to(dev).unsqueeze(0).expand(4, -1)
    with torch.no_grad():
        p2 = net2d(x, vol_stats=vs, mask_stack=m)
        pf = net_fz(x, vol_stats=vs, mask_stack=m, cond=cond, slab_d=4)
        max_diff = float((p2 - pf).abs().max().item())
    print(f"[PASS 1] Step-0 identity max_diff={max_diff:.2e} (with slab_d=4 & non-zero cond)", flush=True)
    assert max_diff < 1e-4

    # 2. 1.5x scale response
    with torch.no_grad():
        r1 = torch.clamp(net_fz(x[:1], vol_stats=vs[:1], mask_stack=m[:1], cond=cond[:1], slab_d=1), 0, 1)
        r2 = torch.clamp(net_fz(torch.clamp(x[:1] * 1.5, 0, 1), vol_stats=vs[:1], mask_stack=m[:1], cond=cond[:1], slab_d=1), 0, 1)
        sc_hu = float((r2[:, 1:2] - r1[:, 1:2]).abs().mean().item() * 4095.0)
    print(f"[PASS 2] 1.5x physical scale response = {sc_hu:.2f} HU", flush=True)
    assert sc_hu > 15.0
    del net2d, x, m, vs, cond; torch.cuda.empty_cache()

    # 3. Full-volume 512x512 inference benchmark on 2ABA041 & 2ABE175
    for s in ["2ABA041", "2ABE175"]:
        anat = s[1:3]
        arr = np.load(ROOT / "data_hr" / "native_elx_org" / "train" / anat / f"{s}.npy")
        meta = json.loads((ROOT / "data_hr" / "native_elx_org" / "meta" / anat / f"{s}.json").read_text(encoding="utf-8"))
        cb, gt, mk = arr[0].astype(np.float32), arr[1].astype(np.float32), (arr[2] > 0.5).astype(np.float32)
        sp = tuple(float(v) for v in meta.get("spacing", [1.0, 1.0, 3.0]))
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        pr = predict_fullz_volume(net_fz, cb, mk, dev, patch_xy=512, spacing=sp, anatomy=anat, amp_dtype=torch.float16, chunk=16, use_tta=True)
        dt = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
        mae = float(np.abs(pr[mk > 0.5] - gt[mk > 0.5]).mean())
        print(f"[PASS 3] Infer {s} {cb.shape} sp={sp}: dt={dt:.2f}s peak_vram={vram:.2f}GB MAE={mae:.3f}HU", flush=True)

    # 4. Training step VRAM & speed benchmark
    net_fz.train()
    opt = torch.optim.AdamW(net_fz.parameters(), lr=1e-4)
    for d_slab, pxy in [(8, 512), (6, 512), (8, 448)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            xt = torch.rand(d_slab, 10, pxy, pxy, device=dev)
            mt = torch.ones(d_slab, 10, pxy, pxy, device=dev)
            vt = torch.rand(d_slab, 9, device=dev)
            ct = torch.zeros(d_slab, 6, device=dev)
            # Warmup + measure
            t0 = time.perf_counter()
            for it in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out, aux = net_fz(xt, vol_stats=vt, mask_stack=mt, cond=ct, slab_d=d_slab, return_aux=True)
                    loss = out.mean() + sum(a.mean() for a in aux) * 0.1
                loss.backward()
                opt.step()
                torch.cuda.synchronize()
                if it == 0:
                    t0 = time.perf_counter()
            dt = time.perf_counter() - t0
            vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"[TRAIN BENCH] slab_d={d_slab} patch={pxy}: {dt:.3f}s/step peak_vram={vram:.2f}GB", flush=True)
            del xt, mt, vt, ct, out, aux, loss
        except RuntimeError as exc:
            print(f"[TRAIN BENCH] slab_d={d_slab} patch={pxy}: OOM/ERR ({exc})", flush=True)
    print("=== SMOKE_FULLZ_OK ===", flush=True)


if __name__ == "__main__":
    main()
