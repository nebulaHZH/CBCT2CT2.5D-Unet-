#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""coarse3d_prior.py — Whole-Body 3D Global Physics Prior (Coarse3D-PhysNet, 64x128x128).

Breaks the 2.5D global-context wall (Lung, Fat, Soft, Air scatter/height drift) in < 0.1s/case!
- 4-level 3D ResUNet with 3D BatchNorm (base_ch=24 -> 48 -> 96 -> 192; ZERO scale blindness!)
- SCIFE3D (9-dim vol_stats_full) + zero-init RegionSpacingFiLM (6-dim)
- Global 3D Self-Attention at bottleneck (pooled 4x8x8 = 256 tokens spanning entire human body!)
- Strictly leak-free 5-fold OOF training inside 618 Train (val 78 & test 78 get 5-fold ensemble mean)
- Zero monai dependency; runs cleanly on .venv_ts (torch 2.6.0+cu124).
"""
from __future__ import annotations

import argparse
import copy
import faulthandler
import json
import math
import pathlib
import random
import sys
import time
from typing import Dict, List, Tuple

faulthandler.enable()

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN
WIN1_RANGE = 2524.0
BONE_01_THRESH = (200.0 - HU_MIN) / HU_RANGE
COARSE_SIZE = (64, 128, 128)


def make_cond_vec(spacing: Tuple[float, float, float], anatomy: str) -> np.ndarray:
    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    a = str(anatomy).strip().upper()
    return np.array([
        np.clip(sx - 1.0, -0.5, 1.0),
        np.clip(sy - 1.0, -0.5, 1.0),
        np.clip((sz - 3.0) / 3.0, -0.8, 1.0),
        1.0 if a == "AB" else 0.0,
        1.0 if a == "HN" else 0.0,
        1.0 if a == "TH" else 0.0,
    ], dtype=np.float32)


class SCIFE3D(nn.Module):
    def __init__(self, stats_dim: int = 9, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(stats_dim, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x_w2: torch.Tensor, vol_stats: torch.Tensor, mk: torch.Tensor) -> torch.Tensor:
        raw = self.mlp(vol_stats.to(x_w2.dtype))
        s = (1.0 + 0.25 * torch.tanh(raw[:, 0])).view(-1, 1, 1, 1, 1)
        t = (0.25 * torch.tanh(raw[:, 1])).view(-1, 1, 1, 1, 1)
        return torch.clamp(s * x_w2 + t, 0.0, 1.0) * mk.to(x_w2.dtype)


class CondFiLM3D(nn.Module):
    def __init__(self, cond_dim: int, channels: int, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, channels * 2))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        g, b = torch.chunk(self.mlp(cond.to(x.dtype)), 2, dim=1)
        g = (0.25 * torch.tanh(g)).view(-1, x.shape[1], 1, 1, 1)
        b = (0.25 * torch.tanh(b)).view(-1, x.shape[1], 1, 1, 1)
        return x * (1.0 + g) + b


class ResBN3d(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(cout)
        self.skip = (
            nn.Identity() if cin == cout
            else nn.Sequential(nn.Conv3d(cin, cout, 1, bias=False), nn.BatchNorm3d(cout))
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class GlobalAttn3D(nn.Module):
    """Global 3D self-attention over pooled (4, 8, 8) = 256 tokens spanning entire human body!"""

    def __init__(self, channels: int, num_heads: int = 6, pool_sz: Tuple[int, int, int] = (4, 8, 8)):
        super().__init__()
        self.pool_sz = pool_sz
        self.pos = nn.Parameter(torch.zeros(1, pool_sz[0] * pool_sz[1] * pool_sz[2], channels))
        nn.init.normal_(self.pos, std=0.02)
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=num_heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Linear(channels, channels * 2), nn.SiLU(), nn.Linear(channels * 2, channels))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        xp = F.adaptive_avg_pool3d(x, self.pool_sz)
        pd, ph, pw = self.pool_sz
        tok = xp.flatten(2).transpose(1, 2)  # (B, 256, C)
        tn = self.norm1(tok) + self.pos.to(tok.dtype)
        a_out, _ = self.attn(tn, tn, tn, need_weights=False)
        tok = tok + a_out
        tok = tok + self.ffn(self.norm2(tok))
        y = tok.transpose(1, 2).view(b, c, pd, ph, pw)
        y = F.interpolate(y, size=(d, h, w), mode="trilinear", align_corners=False)
        return x + self.gamma.to(x.dtype) * y


class Coarse3DPhysNet(nn.Module):
    def __init__(self, base_ch: int = 24):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8  # 24, 48, 96, 192
        self.scife = SCIFE3D()
        self.e1 = ResBN3d(3, c1)         # 64x128x128
        self.e2 = ResBN3d(c1, c2)        # 32x64x64
        self.e3 = ResBN3d(c2, c3)        # 16x32x32
        self.bot = ResBN3d(c3, c4)       # 8x16x16
        self.g_attn = GlobalAttn3D(c4, num_heads=6, pool_sz=(4, 8, 8))
        self.film_bot = CondFiLM3D(6, c4)
        self.film_e3 = CondFiLM3D(6, c3)

        self.d3 = ResBN3d(c4 + c3, c3)
        self.film_d3 = CondFiLM3D(6, c3)
        self.d2 = ResBN3d(c3 + c2, c2)
        self.d1 = ResBN3d(c2 + c1, c1)
        self.head = nn.Conv3d(c1, 1, 1, bias=True)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.fill_(0.3)

    def forward(self, x_cb_w2: torch.Tensor, mk: torch.Tensor, vol_stats: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        w2_cal = self.scife(x_cb_w2, vol_stats, mk)
        w1_cal = torch.clamp(w2_cal * (HU_RANGE / WIN1_RANGE), 0.0, 1.0) * mk
        x = torch.cat([w1_cal, w2_cal, mk], dim=1)

        f1 = self.e1(x)
        f2 = self.e2(F.avg_pool3d(f1, 2, 2))
        f3 = self.film_e3(self.e3(F.avg_pool3d(f2, 2, 2)), cond)
        fb = self.bot(F.avg_pool3d(f3, 2, 2))
        fb = self.film_bot(self.g_attn(fb), cond)

        u3 = self.film_d3(self.d3(torch.cat([F.interpolate(fb, size=f3.shape[-3:], mode="trilinear", align_corners=False), f3], dim=1)), cond)
        u2 = self.d2(torch.cat([F.interpolate(u3, size=f2.shape[-3:], mode="trilinear", align_corners=False), f2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=f1.shape[-3:], mode="trilinear", align_corners=False), f1], dim=1))
        return torch.clamp(self.head(u1), 0.0, 1.0)


def build_cache(native_dir: pathlib.Path, cache_dir: pathlib.Path, split_path: pathlib.Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sp = json.loads(split_path.read_text(encoding="utf-8"))
    all_subjs = sorted(set(sp["train"]) | set(sp["val"]) | set(sp["test"]))
    todo = [s for s in all_subjs if not (cache_dir / f"{s}.npz").is_file()]
    print(f"[CACHE] total={len(all_subjs)} cached={len(all_subjs)-len(todo)} todo={len(todo)}", flush=True)
    t0 = time.perf_counter()
    for i, s in enumerate(todo, 1):
        anat = s[1:3]
        arr = np.load(native_dir / "train" / anat / f"{s}.npy")
        mp = native_dir / "meta" / anat / f"{s}.json"
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        cb = np.clip(arr[0].astype(np.float32), HU_MIN, HU_MAX)
        ct = np.clip(arr[1].astype(np.float32), HU_MIN, HU_MAX)
        mk = (arr[2] > 0.5).astype(np.float32)

        cb_t = torch.from_numpy((cb - HU_MIN) / HU_RANGE)[None, None]
        ct_t = torch.from_numpy((ct - HU_MIN) / HU_RANGE)[None, None]
        mk_t = torch.from_numpy(mk)[None, None]
        cb_c = F.interpolate(cb_t, size=COARSE_SIZE, mode="trilinear", align_corners=False)[0, 0].numpy()
        ct_c = F.interpolate(ct_t, size=COARSE_SIZE, mode="trilinear", align_corners=False)[0, 0].numpy()
        mk_c = (F.interpolate(mk_t, size=COARSE_SIZE, mode="nearest")[0, 0].numpy() > 0.5).astype(np.float16)
        cb_c = (cb_c * mk_c).astype(np.float16)
        ct_c = (ct_c * mk_c).astype(np.float16)

        stats9 = meta.get("vol_stats_full")
        if not stats9 or len(stats9) != 9:
            vals = np.clip((cb[mk > 0.5] - HU_MIN) / HU_RANGE, 0.0, 1.0)
            qs = np.percentile(vals, [5, 10, 25, 50, 75, 90, 95])
            stats9 = list(qs) + [float(vals.mean()), float(vals.std())]
        cond = make_cond_vec(meta.get("spacing", [1.0, 1.0, 3.0]), anat)
        np.savez(
            cache_dir / f"{s}.npz",
            cb=cb_c, ct=ct_c, mk=mk_c,
            vs=np.array(stats9, dtype=np.float32),
            cond=cond,
        )
        if i % 100 == 0 or i == len(todo):
            print(f"  [CACHE {i}/{len(todo)}] dt={time.perf_counter()-t0:.1f}s", flush=True)


def make_stratified_folds(subjs: List[str], n_folds: int = 5, seed: int = 42) -> List[List[str]]:
    rng = random.Random(seed)
    strata: Dict[str, List[str]] = {}
    for s in sorted(subjs):
        strata.setdefault(s[1:4], []).append(s)
    folds: List[List[str]] = [[] for _ in range(n_folds)]
    for k in sorted(strata):
        lst = sorted(strata[k])
        rng.shuffle(lst)
        for i, s in enumerate(lst):
            folds[i % n_folds].append(s)
    return [sorted(f) for f in folds]


def _load_cache_item(p: pathlib.Path) -> Dict[str, np.ndarray]:
    z = np.load(p)
    return {"cb": z["cb"].astype(np.float32), "ct": z["ct"].astype(np.float32), "mk": z["mk"].astype(np.float32), "vs": z["vs"].astype(np.float32), "cond": z["cond"].astype(np.float32)}


def _aug_3d(item: Dict[str, np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cb = torch.from_numpy(item["cb"].copy()).unsqueeze(0)
    ct = torch.from_numpy(item["ct"].copy()).unsqueeze(0)
    mk = torch.from_numpy(item["mk"].copy()).unsqueeze(0)
    vs = item["vs"].copy()
    cond = torch.from_numpy(item["cond"].copy())

    if random.random() < 0.5:
        cb = cb.flip(-1); ct = ct.flip(-1); mk = mk.flip(-1)
    if random.random() < 0.4:
        # Mild XY affine (keeps full 3D body geometry clean!)
        angle = random.uniform(-0.12, 0.12)
        sx, sy = random.uniform(0.94, 1.06), random.uniform(0.94, 1.06)
        tx, ty = random.uniform(-0.04, 0.04), random.uniform(-0.04, 0.04)
        ca, sa = math.cos(angle), math.sin(angle)
        theta = torch.tensor([[ca / sx, -sa / sy, 0.0, tx], [sa / sx, ca / sy, 0.0, ty], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float32).unsqueeze(0)
        grid = F.affine_grid(theta, (1, 1) + COARSE_SIZE, align_corners=False)
        cb = F.grid_sample(cb.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
        ct = F.grid_sample(ct.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
        mk = (F.grid_sample(mk.unsqueeze(0), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(0) > 0.5).float()
        cb = cb * mk; ct = ct * mk

    shift_d, scale_f = 0.0, 1.0
    if random.random() < 0.5:
        shift_d = random.uniform(-0.05, 0.05)
        cb = cb + shift_d
    if random.random() < 0.5:
        scale_f = random.uniform(0.92, 1.08)
        cb = cb * scale_f
    cb = torch.clamp(cb, 0.0, 1.0) * mk
    vs[:8] = np.clip((vs[:8] * scale_f) + shift_d, 0.0, 1.0)
    vs[8] = np.float32(vs[8] * abs(scale_f))
    return cb, ct, mk, torch.from_numpy(vs), cond


def _coarse_loss(p: torch.Tensor, g: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    pf, gf, mf = p.float(), g.float(), m.float()
    l1 = ((pf - gf).abs() * mf).sum() / mf.sum().clamp(min=1.0)
    bm = mf * (gf >= BONE_01_THRESH).float()
    l_bone = ((pf - gf).abs() * bm).sum() / bm.sum().clamp(min=1.0) if bm.sum() >= 8.0 else l1.new_zeros(())
    mz = mf[:, :, 1:] * mf[:, :, :-1]
    l_z = (((pf[:, :, 1:] - pf[:, :, :-1]) - (gf[:, :, 1:] - gf[:, :, :-1])).abs() * mz).sum() / mz.sum().clamp(min=1.0)
    my = mf[:, :, :, 1:] * mf[:, :, :, :-1]
    mx = mf[:, :, :, :, 1:] * mf[:, :, :, :, :-1]
    l_xy = 0.5 * (
        (((pf[:, :, :, 1:] - pf[:, :, :, :-1]) - (gf[:, :, :, 1:] - gf[:, :, :, :-1])).abs() * my).sum() / my.sum().clamp(min=1.0)
        + (((pf[:, :, :, :, 1:] - pf[:, :, :, :, :-1]) - (gf[:, :, :, :, 1:] - gf[:, :, :, :, :-1])).abs() * mx).sum() / mx.sum().clamp(min=1.0)
    )
    return l1 + 0.40 * l_bone + 0.20 * l_z + 0.10 * l_xy


@torch.no_grad()
def _predict_one(net: nn.Module, item: Dict[str, np.ndarray], dev: torch.device) -> np.ndarray:
    net.eval()
    cb = torch.from_numpy(item["cb"]).unsqueeze(0).unsqueeze(0).to(dev)
    mk = torch.from_numpy(item["mk"]).unsqueeze(0).unsqueeze(0).to(dev)
    vs = torch.from_numpy(item["vs"]).unsqueeze(0).to(dev)
    cond = torch.from_numpy(item["cond"]).unsqueeze(0).to(dev)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
        p1 = net(cb, mk, vs, cond).float()
        p2 = net(cb.flip(-1), mk.flip(-1), vs, cond).float().flip(-1)
    p = (0.5 * (p1 + p2))[0, 0].cpu().numpy() * item["mk"]
    return np.clip(p, 0.0, 1.0).astype(np.float32)


def train_fold(
    fold_idx: int,
    train_subjs: List[str],
    val_subjs: List[str],
    cache_mem: Dict[str, Dict[str, np.ndarray]],
    out_dir: pathlib.Path,
    steps: int,
    lr: float,
    dev: torch.device,
    seed: int = 42,
) -> pathlib.Path:
    best_p = out_dir / f"fold{fold_idx}_best.pt"
    latest_p = out_dir / f"fold{fold_idx}_latest.pt"
    if best_p.is_file():
        ck_done = torch.load(best_p, map_location="cpu", weights_only=False)
        if ck_done.get("finished"):
            print(f"[FOLD {fold_idx}] Already finished (val_mae={ck_done['val_mae']:.3f} HU)", flush=True)
            return best_p

    random.seed(seed + fold_idx * 101); np.random.seed(seed + fold_idx * 101); torch.manual_seed(seed + fold_idx * 101)
    net = Coarse3DPhysNet(base_ch=24).to(dev)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    step, best_mae = 0, float("inf")
    if latest_p.is_file():
        ck = torch.load(latest_p, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model_state_dict"]); ema.load_state_dict(ck["ema_state_dict"])
        opt.load_state_dict(ck["opt_state_dict"])
        step = int(ck["step"]); best_mae = float(ck["best_mae"])
        sched_sd = ck["sched_state_dict"]
        prev_target = int(ck.get("target_steps", sched_sd.get("T_max", -1)))
        if prev_target == steps:
            rem_t = int(sched_sd.get("T_max", steps))
            if rem_t != steps:
                for pg in opt.param_groups:
                    pg.pop("initial_lr", None)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rem_t, eta_min=1e-5)
            sched.load_state_dict(sched_sd)
        else:
            cur_lr = float(opt.param_groups[0]["lr"])
            rem = max(1, steps - step)
            for pg in opt.param_groups:
                pg.pop("initial_lr", None)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rem, eta_min=1e-5)
            print(f"[FOLD {fold_idx}] Rebuilt cosine scheduler: target {prev_target} -> {steps} (rem={rem}, lr={cur_lr:.2e})", flush=True)
        print(f"[FOLD {fold_idx}] Resumed step {step}/{steps} (best={best_mae:.3f})", flush=True)
    else:
        print(f"[FOLD {fold_idx}] Training {steps} steps (params={sum(p.numel() for p in net.parameters()):,}, train={len(train_subjs)}, val={len(val_subjs)})", flush=True)

    t0 = time.perf_counter()
    loss_acc = 0.0
    loss_cnt = 0
    net.train()
    while step < steps:
        picks = random.sample(train_subjs, k=2)
        b_cb, b_ct, b_mk, b_vs, b_cond = zip(*[_aug_3d(cache_mem[s]) for s in picks])
        cb = torch.stack(b_cb).to(dev, non_blocking=True)
        ct = torch.stack(b_ct).to(dev, non_blocking=True)
        mk = torch.stack(b_mk).to(dev, non_blocking=True)
        vs = torch.stack(b_vs).to(dev, non_blocking=True)
        cond = torch.stack(b_cond).to(dev, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            pred = net(cb, mk, vs, cond)
            loss = _coarse_loss(pred, ct, mk)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at fold {fold_idx} step {step+1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), net.parameters()):
                pe.data.mul_(0.995).add_(pm.data, alpha=0.005)
            for be, bm in zip(ema.buffers(), net.buffers()):
                be.data.copy_(bm.data)
        step += 1; loss_acc += float(loss.item()); loss_cnt += 1

        if step % 500 == 0 or step == steps:
            maes = []
            for s in val_subjs:
                pr = _predict_one(ema, cache_mem[s], dev)
                it = cache_mem[s]; m = it["mk"] > 0.5
                maes.append(float(np.abs(pr[m] - it["ct"][m]).mean() * HU_RANGE))
            v_mae = float(np.mean(maes))
            tag = ""
            if v_mae < best_mae:
                best_mae = v_mae
                tmp = best_p.with_suffix(".tmp")
                torch.save({"step": step, "model_state_dict": ema.state_dict(), "val_mae": v_mae, "finished": (step == steps)}, tmp)
                tmp.replace(best_p)
                tag = " *BEST*"
            elif step == steps:
                ck_b = torch.load(best_p, map_location="cpu", weights_only=False)
                ck_b["finished"] = True
                tmp = best_p.with_suffix(".tmp"); torch.save(ck_b, tmp); tmp.replace(best_p)
            tmp_l = latest_p.with_suffix(".tmp")
            torch.save({"step": step, "target_steps": steps, "model_state_dict": net.state_dict(), "ema_state_dict": ema.state_dict(),
                        "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(), "best_mae": best_mae}, tmp_l)
            tmp_l.replace(latest_p)
            print(f"  [F{fold_idx} {step:4d}/{steps}] loss={loss_acc/max(1,loss_cnt):.4f} coarse_val_MAE={v_mae:.3f}HU (best={best_mae:.3f}) dt={time.perf_counter()-t0:.1f}s{tag}", flush=True)
            loss_acc = 0.0; loss_cnt = 0; t0 = time.perf_counter()
            net.train()
        elif step % 250 == 0:
            tmp_l = latest_p.with_suffix(".tmp")
            torch.save({"step": step, "target_steps": steps, "model_state_dict": net.state_dict(), "ema_state_dict": ema.state_dict(),
                        "opt_state_dict": opt.state_dict(), "sched_state_dict": sched.state_dict(), "best_mae": best_mae}, tmp_l)
            tmp_l.replace(latest_p)
            print(f"  [F{fold_idx} {step:4d}/{steps}] ckpt saved (loss={loss_acc/max(1,loss_cnt):.4f})", flush=True)
    return best_p


def eval_upsampled_native(preds_dir: pathlib.Path, native_dir: pathlib.Path, subjs: List[str], out_json: pathlib.Path) -> Dict:
    t_defs = [("air", -1024, -600), ("lung", -600, -200), ("fat", -200, -50), ("soft", -50, 200), ("bone", 200, 3072)]
    maes, psnrs, zgs = [], [], []
    t_mae = {k: [] for k, _, _ in t_defs}
    t_bias = {k: [] for k, _, _ in t_defs}
    by_anat: Dict[str, List[float]] = {"AB": [], "HN": [], "TH": []}
    by_cen: Dict[str, List[float]] = {}
    for s in sorted(subjs):
        anat, cen = s[1:3], s[3:4]
        arr = np.load(native_dir / "train" / anat / f"{s}.npy")
        gt, mk = arr[1].astype(np.float32), arr[2] > 0.5
        p_c = np.load(preds_dir / f"{s}.npy").astype(np.float32)
        p_up = F.interpolate(torch.from_numpy(p_c)[None, None], size=gt.shape, mode="trilinear", align_corners=False)[0, 0].numpy()
        pr_hu = np.where(mk, np.clip(p_up * HU_RANGE + HU_MIN, HU_MIN, HU_MAX), HU_MIN)
        diff = pr_hu - gt
        m_mae = float(np.abs(diff[mk]).mean())
        mse = float((diff[mk] ** 2).mean())
        psnr = float(10.0 * np.log10((HU_RANGE ** 2) / max(mse, 1e-6)))
        mz = mk[1:] & mk[:-1]
        zg = float(np.abs((pr_hu[1:] - pr_hu[:-1]) - (gt[1:] - gt[:-1]))[mz].mean())
        maes.append(m_mae); psnrs.append(psnr); zgs.append(zg)
        by_anat[anat].append(m_mae); by_cen.setdefault(cen, []).append(m_mae)
        for k, lo, hi in t_defs:
            tm = mk & (gt >= lo) & (gt < hi)
            if tm.any():
                t_mae[k].append(float(np.abs(diff[tm]).mean()))
                t_bias[k].append(float(diff[tm].mean()))
    res = {
        "n": len(maes),
        "mae": float(np.mean(maes)),
        "mae_std": float(np.std(maes)),
        "psnr": float(np.mean(psnrs)),
        "zgrad": float(np.mean(zgs)),
        "by_tissue": {k: {"mae": float(np.mean(t_mae[k])), "bias": float(np.mean(t_bias[k]))} for k, _, _ in t_defs if t_mae[k]},
        "by_anatomy": {k: float(np.mean(v)) for k, v in by_anat.items() if v},
        "by_center": {k: float(np.mean(v)) for k, v in sorted(by_cen.items())},
    }
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[COARSE3D NATIVE VAL n={res['n']}] MAE={res['mae']:.3f}+/-{res['mae_std']:.2f} PSNR={res['psnr']:.3f} Zgrad={res['zgrad']:.2f}", flush=True)
    print("  tissues:", {k: f"{v['mae']:.2f}({v['bias']:+.1f})" for k, v in res["by_tissue"].items()}, flush=True)
    print("  anatomy:", {k: round(v, 2) for k, v in res["by_anatomy"].items()}, "| center:", {k: round(v, 2) for k, v in res["by_center"].items()}, flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cache", "oof618", "full774"], required=True)
    ap.add_argument("--native_dir", default="data_hr/native_elx_org")
    ap.add_argument("--split_file", default="splits/seed42_2025_ALL.json")
    ap.add_argument("--cache_dir", default="exp_v10_top3_axial/_tmp/coarse_cache_64x128x128")
    ap.add_argument("--out_dir", default="exp_v10_top3_axial/checkpoints/coarse3d_oof618")
    ap.add_argument("--preds_dir", default="exp_v10_top3_axial/_tmp/coarse3d_preds_618")
    ap.add_argument("--eval_json", default="exp_v10_top3_axial/eval_coarse3d_val.json")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.set_num_threads(2)
    native_dir = ROOT / a.native_dir
    split_path = ROOT / a.split_file
    cache_dir = ROOT / a.cache_dir

    if a.mode == "cache":
        build_cache(native_dir, cache_dir, split_path)
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = json.loads(split_path.read_text(encoding="utf-8"))
    out_dir = ROOT / a.out_dir; out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = ROOT / a.preds_dir; preds_dir.mkdir(parents=True, exist_ok=True)

    all_subjs = sorted(set(sp["train"]) | set(sp["val"]) | set(sp["test"]))
    print(f"[LOAD] Loading {len(all_subjs)} cached 64x128x128 volumes into RAM...", flush=True)
    cache_mem = {s: _load_cache_item(cache_dir / f"{s}.npz") for s in all_subjs}

    if a.mode == "oof618":
        pool = sorted(sp["train"])
        ext_eval = sorted(set(sp["val"]) | set(sp["test"]))
    else:
        pool = all_subjs
        ext_eval = []

    folds = make_stratified_folds(pool, n_folds=5, seed=a.seed)
    fold_ckpts = []
    for k in range(5):
        vf = folds[k]
        tf = sorted([s for j, f in enumerate(folds) if j != k for s in f])
        fold_ckpts.append(train_fold(k, tf, vf, cache_mem, out_dir, a.steps, a.lr, dev, seed=a.seed))

    # Export strictly leak-free OOF predictions for pool, and 5-fold ensemble mean for ext_eval
    net = Coarse3DPhysNet(base_ch=24).to(dev)
    ext_acc = {s: np.zeros(COARSE_SIZE, dtype=np.float32) for s in ext_eval}
    for k, cp in enumerate(fold_ckpts):
        ck = torch.load(cp, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model_state_dict"]); net.eval()
        for s in folds[k]:
            np.save(preds_dir / f"{s}.npy", _predict_one(net, cache_mem[s], dev).astype(np.float16))
        for s in ext_eval:
            ext_acc[s] += _predict_one(net, cache_mem[s], dev)
    for s in ext_eval:
        np.save(preds_dir / f"{s}.npy", (ext_acc[s] / 5.0).astype(np.float16))
    print(f"[EXPORTED] {len(pool)} OOF + {len(ext_eval)} 5-fold-ens coarse predictions -> {preds_dir}", flush=True)

    if a.mode == "oof618":
        eval_upsampled_native(preds_dir, native_dir, sp["val"], ROOT / a.eval_json)
    else:
        # Compute full-774 OOF native MAE summary
        eval_upsampled_native(preds_dir, native_dir, all_subjs, ROOT / a.eval_json)


if __name__ == "__main__":
    main()
