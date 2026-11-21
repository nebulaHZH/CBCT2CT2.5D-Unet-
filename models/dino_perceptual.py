#!/usr/bin/env python3
"""dino_perceptual.py — DINOv3 冻结特征的语义感知损失（2025–2026 做法）。

思路
----
逐体素 L1 只管"每个点像不像"，不管"结构/语义像不像"。在低密度区（气体 vs 脂肪 vs
软组织）CBCT 本身对比度差，L1 会把它们平均成中间值（实测：空气 +188 HU、骨 −188 HU）。
用一个**冻结的 DINOv3**（自监督基础模型，2025）在特征空间约束 sCT 与 GT 的语义一致性，
相当于给模型一个"解剖常识"的先验，而不需要额外标注。

实现要点
--------
* DINOv3 完全冻结（eval + no_grad），不占优化器、不改梯度路径；
* 输入：HU → 固定窗 [win_lo, win_hi] → [0,1] → 复制 3 通道 → ImageNet 归一化；
* 取 ViT 中间层特征，按通道 L2 归一化后算 1 − 余弦相似度；
* 只在体轮廓内（mask 下采样后 >0.5 的 patch）取平均；
* 损失量级约 0.2–0.6，权重建议 0.02–0.08（相对 L1 的 ~0.02–0.03）。

用法（训练脚本里）：
    dino = DinoV3Perceptual(layers=(2, 5, 8, 11), size=224,
                            win=(-1024.0, 1000.0)).to(device)
    loss = loss + w * dino(pred01, gt01, mask)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _hu_to_rgb(hu01: torch.Tensor, win_lo: float, win_hi: float) -> torch.Tensor:
    """[0,1] 归一化域 → HU → 固定窗 → ImageNet 归一化的 3 通道张量。"""
    hu = hu01 * HU_RANGE + HU_MIN
    x = (hu - win_lo) / max(win_hi - win_lo, 1e-6)
    x = x.clamp(0.0, 1.0).repeat(1, 3, 1, 1)
    mean = torch.tensor(_IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


class DinoV3Perceptual(nn.Module):
    """冻结 DINOv3 的多层特征余弦距离。

    Args:
        model_name: timm 模型名（默认 ViT-S/16，~22M 参数，显存友好）
        layers:     取哪些 block 的输出（0-based，ViT-S 共 12 层）
        size:       输入边长（224 = 预训练分辨率；256 也可，但需确认 RoPE 兼容）
        win:        (lo, hi)，HU 显示窗
    """

    def __init__(self, model_name: str = "vit_small_patch16_dinov3",
                 layers: tuple[int, ...] = (2, 5, 8, 11),
                 size: int = 224, win: tuple[float, float] = (-1024.0, 1000.0)):
        super().__init__()
        import timm  # 延迟导入：没装 timm 时其它训练路径不受影响

        self.net = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.layers = tuple(int(i) for i in layers)
        self.size = int(size)
        self.win = (float(win[0]), float(win[1]))

    def train(self, mode: bool = True):          # 永远保持 eval
        return super().train(False)

    def forward(self, pred01: torch.Tensor, gt01: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """pred01/gt01: (B,1,H,W) 归一化到 [0,1]；mask: (B,1,H,W) 0/1。"""
        p = _hu_to_rgb(pred01.float(), *self.win)
        g = _hu_to_rgb(gt01.float(), *self.win)
        if p.shape[-1] != self.size:
            p = F.interpolate(p, size=(self.size, self.size), mode="bilinear",
                              align_corners=False)
            g = F.interpolate(g, size=(self.size, self.size), mode="bilinear",
                              align_corners=False)
        with torch.no_grad():                      # GT 分支不需要梯度
            fg = self.net.forward_intermediates(g, indices=self.layers,
                                                output_fmt="NCHW",
                                                intermediates_only=True)
        fp = self.net.forward_intermediates(p, indices=self.layers,
                                            output_fmt="NCHW",
                                            intermediates_only=True)
        total = pred01.new_zeros(())
        n = 0
        for a, b in zip(fp, fg):
            a = F.normalize(a.float(), dim=1)
            b = F.normalize(b.float(), dim=1)
            sim = (a * b).sum(1, keepdim=True)              # (B,1,h,w)
            if mask is not None:
                m = F.adaptive_avg_pool2d(mask.float(), sim.shape[-2:]) > 0.5
                if int(m.sum()) == 0:                       # 边缘层：体轮廓在 patch 级消失
                    m = torch.ones_like(m, dtype=torch.bool)
                denom = m.sum().clamp(min=1)
                total = total + ((1.0 - sim) * m).sum() / denom
            else:
                total = total + (1.0 - sim).mean()
            n += 1
        return total / max(n, 1)
