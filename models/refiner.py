#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""refiner.py — 第二阶段残差修正网络（cascade refiner）。

动机（来自误差诊断）：一阶段模型把 HU 动态范围"压缩"了——空气/脂肪被抬高、骨被压低。
一阶段的输入已经包含了同样的 CBCT，所以再训一个同构模型没意义；
但一个**看得到一阶段 sCT 的空间残差修正网络**可以学到"哪里该更黑/更白"，
用空间上下文纠正系统性偏差（而不是全局 LUT 那种把误差搬家的做法）。

输入：5 层 CBCT 窗 + 中心层一阶段 sCT（6 通道）
输出：中心层残差（限幅 ±max_res），refined = clamp(sct + res, 0, 1)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from monai.networks.nets import UNet

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN


class RefinerUNet(nn.Module):
    def __init__(self, in_channels: int = 6, base_ch: int = 32,
                 num_res_units: int = 2, max_res: float = 0.12):
        super().__init__()
        self.net = UNet(
            spatial_dims=2, in_channels=in_channels, out_channels=1,
            channels=(base_ch, base_ch * 2, base_ch * 4, base_ch * 8),
            strides=(2, 2, 2), num_res_units=num_res_units,
        )
        self.max_res = float(max_res)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,6,H,W)；返回 refined（B,1,H,W，[0,1]）。"""
        sct = x[:, -1:, :, :]
        res = torch.tanh(self.net(x)) * self.max_res
        return torch.clamp(sct + res, 0.0, 1.0)
