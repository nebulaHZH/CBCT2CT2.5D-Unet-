# -*- coding: utf-8 -*-
"""CBCT 杯状伪影校正：用 CBCT 自身的径向剖面把中心-边缘的亮度差压平。

原理：散射使重建值随离体心距离变化（中心偏低），这是一个只依赖位置的乘性/加性偏差，
2.5D 卷积网络看不到全局半径，因此学不到；但可以用 CBCT 自身估计并直接减掉。
推理时不需要 CT，只要 CBCT 和 body mask。
"""
from __future__ import annotations

import numpy as np


def radial_profile(cbct: np.ndarray, mask: np.ndarray, bins: int = 12):
    """逐层估计 CBCT 在 body mask 内的径向均值剖面（归一化半径 0..1）。"""
    prof = np.zeros(bins)
    cnt = np.zeros(bins)
    ys, xs = np.mgrid[0:cbct.shape[1], 0:cbct.shape[2]]
    for z in range(cbct.shape[0]):
        mz = mask[z] > 0.5
        if mz.sum() < 200:
            continue
        cy, cx = ys[mz].mean(), xs[mz].mean()
        r = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
        rmax = r[mz].max()
        if rmax <= 1:
            continue
        rb = (r / rmax * bins).astype(int).clip(0, bins - 1)
        vals = cbct[z][mz]
        idx = rb[mz]
        np.add.at(prof, idx, vals)
        np.add.at(cnt, idx, 1)
    ok = cnt > 0
    prof[ok] /= cnt[ok]
    # 缺失的半径箱用最近的已有值填充
    if ok.any():
        first = np.argmax(ok)
        for i in range(bins):
            if not ok[i]:
                prof[i] = prof[first]
    return prof


def apply_correction(cbct: np.ndarray, mask: np.ndarray, bins: int = 12,
                     strength: float = 1.0) -> np.ndarray:
    """把径向剖面的偏离量减掉，使体内各半径的均值一致。"""
    prof = radial_profile(cbct, mask, bins)
    body_mean = float(cbct[mask > 0.5].mean())
    delta = (prof - body_mean) * strength          # 每个半径箱要减掉多少

    out = cbct.copy()
    ys, xs = np.mgrid[0:cbct.shape[1], 0:cbct.shape[2]]
    for z in range(cbct.shape[0]):
        mz = mask[z] > 0.5
        if mz.sum() < 200:
            continue
        cy, cx = ys[mz].mean(), xs[mz].mean()
        r = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
        rmax = r[mz].max()
        if rmax <= 1:
            continue
        rb = (r / rmax * bins).astype(int).clip(0, bins - 1)
        # 只修正体内，体外保持原值（后续反正会被掩膜掉）
        out[z][mz] = out[z][mz] - delta[rb[mz]]
    return out


def radial_bias(cbct, ct, mask, bins=12):
    """返回 (半径箱, 平均偏差, 像素数)，用于验证校正是否把偏差压平。"""
    tot = np.zeros(bins)
    n = np.zeros(bins)
    ys, xs = np.mgrid[0:cbct.shape[1], 0:cbct.shape[2]]
    for z in range(cbct.shape[0]):
        mz = mask[z] > 0.5
        if mz.sum() < 200:
            continue
        cy, cx = ys[mz].mean(), xs[mz].mean()
        r = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
        rmax = r[mz].max()
        if rmax <= 1:
            continue
        rb = (r / rmax * bins).astype(int).clip(0, bins - 1)
        d = (cbct[z] - ct[z])[mz]
        np.add.at(tot, rb[mz], d)
        np.add.at(n, rb[mz], 1)
    ok = n > 0
    return tot[ok] / n[ok], n[ok]
