# -*- coding: utf-8 -*-
"""TBL: Tissue-Bias Loss + 边缘梯度损失。

设计依据（2026-11 AB 测试集逐类误差分解）：

    组织      体素占比  误差占比  该类MAE   偏差
    空气       15.3%    22.9%    101.2   +75.0
    脂肪/肺    35.8%    39.8%     75.3   +30.9
    软组织     45.7%    30.4%     45.1   -25.3
    骨          3.2%     6.9%    143.1  -106.9

两个关键观察：
1) 空气与脂肪存在巨大的**系统性正偏**（+75 / +31）。逐体素 L1 对这种"整片偏一点"
   不敏感——每个体素梯度很小，平均后几乎为零——误差因此长期存在。
   解药是把**每类组织的平均偏差**单独拉出来惩罚（一阶统计量匹配）。
2) 46.8% 的误差集中在 1 体素界面壳层，且输出偏平滑（高频能量仅为 GT 的 43%）。
   用梯度幅值做监督（EAGLE-lite）比"用边界图加权"更直接，且不引入额外参数。

这两个项都无需新网络、无需额外前向，计算量可忽略。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# 组织分箱（HU），与误差分解表一致
_TISSUE_BINS = (
    (-1024.0, -800.0),   # air
    (-800.0, -50.0),     # lung / fat
    (-50.0, 200.0),      # soft tissue
    (200.0, 3000.0),     # bone
)


def tissue_bias_loss(pred01: torch.Tensor, gt01: torch.Tensor, mask: torch.Tensor,
                     hu_min: float = -1024.0, hu_range: float = 4095.0,
                     weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)) -> torch.Tensor:
    """按组织类别约束平均偏差为零。

    先按 GT 的 HU 把体内体素分成 4 类，再对每类求 (pred-gt) 的均值，
    惩罚其绝对值。L1 让每个体素尽量对，这一项让"整类不许偏"。
    """
    gt_hu = gt01 * hu_range + hu_min
    err = (pred01 - gt01) * hu_range            # 单位 HU
    m = mask > 0.5
    loss = pred01.new_zeros(())
    n_valid = 0
    for (lo, hi), w in zip(_TISSUE_BINS, weights):
        sel = m & (gt_hu >= lo) & (gt_hu < hi)
        cnt = sel.float().sum()
        if float(cnt) < 64:                      # 该类体素太少，跳过
            continue
        mean_err = (err * sel).sum() / cnt
        loss = loss + w * mean_err.abs()
        n_valid += 1
    return loss / max(n_valid, 1)


def edge_magnitude_loss(pred01: torch.Tensor, gt01: torch.Tensor,
                        mask: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """梯度幅值的 L1（EAGLE-lite）：直接监督边缘强度，改善过平滑。

    与"边界 BCE 加权"不同，这里不要求网络预测边界位置，只要求
    |∇pred| 在统计上与 |∇gt| 一致 —— 不引入选择性问题。
    """
    def grad(x):
        gx = F.pad((x[:, :, :, 1:] - x[:, :, :, :-1]).abs(), (0, 1, 0, 0))
        gy = F.pad((x[:, :, 1:, :] - x[:, :, :-1, :]).abs(), (0, 0, 0, 1))
        return gx + gy

    gp, gg = grad(pred01), grad(gt01)
    m = (mask > 0.5).to(gp.dtype)
    diff = (gp - gg).abs() * m
    denom = m.sum().clamp_min(1.0)
    return diff.sum() / denom * 100.0            # 缩放回 HU 量级便于调权重
