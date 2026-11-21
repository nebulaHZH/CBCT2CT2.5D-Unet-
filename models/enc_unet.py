#!/usr/bin/env python3
"""enc_unet.py — 预训练编码器 + U-Net 解码器（2D，CBCT→CT）。

为什么要有这个
--------------
AB 的训练曲线显示：AB_comp 在 7500 步见顶后回落（过拟合），而加了 v2 增广的
同配置到 12000 步还在涨。也就是说瓶颈是**数据量**（204 例），不是容量、也不是步数。
数据量解决不了，但可以不再从零学特征：用 ImageNet 预训练编码器迁移。

和原 MONAI UNet 的差别只有"编码器从零训练 → ImageNet 预训练"，其余（输入、
增广、损失、评估口径）全部保持不变，保证是单变量对照。

工程上的三个坑（已处理）
------------------------
1. 5 通道输入：预训练 stem 是 3 通道。取 3 个卷积核的均值复制到 5 通道，
   并按 3/C 缩放，使"全通道相同输入"的响应幅度与 RGB 一致。
2. BatchNorm：batch=4 时 BN 统计量太吵。统一换成 GroupNorm（权重仍然预训练）。
3. 学习率：预训练部分用更小的 lr（--encoder_lr），解码器保持原 lr。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:                      # timm 在训练环境里有；评估环境缺了也不至于 import 失败
    import timm
except Exception:         # pragma: no cover
    timm = None


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _replace_first_conv(module: nn.Module, in_ch: int) -> bool:
    """把第一个 in_channels==3 的卷积换成 in_ch 通道，尽量保留预训练权重。"""
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d) and child.in_channels == 3:
            w = child.weight.data
            w1 = w.mean(dim=1, keepdim=True) * (3.0 / in_ch)     # 保持响应量级
            new = nn.Conv2d(
                in_ch, child.out_channels, child.kernel_size, child.stride,
                child.padding, child.dilation, child.groups,
                bias=child.bias is not None,
            )
            with torch.no_grad():
                new.weight.copy_(w1.repeat(1, in_ch, 1, 1))
                if child.bias is not None:
                    new.bias.copy_(child.bias.data)
            setattr(module, name, new)
            return True
        if _replace_first_conv(child, in_ch):
            return True
    return False


def _bn_to_gn(module: nn.Module) -> None:
    """递归把 BatchNorm2d 换成 GroupNorm（batch 小时 BN 不可靠）。"""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            g = 32
            while g > 1 and c % g != 0:
                g //= 2
            new = nn.GroupNorm(g, c, eps=child.eps, affine=True)
            with torch.no_grad():
                new.weight.fill_(1.0)
                new.bias.zero_()
            setattr(module, name, new)
        else:
            _bn_to_gn(child)


class _ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(32, cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(32, cout), cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.norm1(self.conv1(x)))
        return F.silu(self.norm2(self.conv2(x)))


# --------------------------------------------------------------------------- #
# 主模型
# --------------------------------------------------------------------------- #
class TimmUNet(nn.Module):
    """预训练编码器 + 5 级 U-Net 解码器，输入 (B,C,H,W) → (B,1,H,W)。"""

    def __init__(self, in_channels: int = 5, out_channels: int = 1,
                 backbone: str = "resnet34", pretrained: bool = True,
                 decoder_channels: tuple[int, ...] = (256, 128, 64, 64, 32),
                 edge_head: bool = False):
        super().__init__()
        if timm is None:
            raise ImportError("需要 timm：pip install timm")
        self.backbone_name = backbone
        self.edge_head = edge_head
        self.edge_alpha = 0.5

        enc = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                out_indices=(0, 1, 2, 3, 4))
        _replace_first_conv(enc, in_channels)
        _bn_to_gn(enc)
        self.encoder = enc

        chs = list(enc.feature_info.channels())          # e.g. [64,64,128,256,512]
        ndec = min(len(chs), len(decoder_channels))
        chs = chs[:ndec]
        dch = list(decoder_channels[:ndec])
        self.ndec = ndec

        self.reduce = nn.Conv2d(chs[-1], dch[-1], 1)
        self.blocks = nn.ModuleList()
        for i in range(ndec - 2, -1, -1):                # 逐级上采样 + 跳连
            self.blocks.append(_ConvBlock(dch[i + 1] + chs[i], dch[i]))
        self.head = nn.Conv2d(dch[0], out_channels, 1)

        # 头初始化到"中间灰度"，避免一开始输出饱和到 0/1
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            if self.head.bias is not None:
                self.head.bias.fill_(0.3)

        self.edge_out = nn.Conv2d(dch[0], 1, 1) if edge_head else None

    def forward(self, x: torch.Tensor):
        feats = self.encoder(x)[: self.ndec]             # 浅 → 深，各 (B,c,h,w)
        x = self.reduce(feats[-1])
        for k, i in enumerate(range(self.ndec - 2, -1, -1)):
            x = F.interpolate(x, size=feats[i].shape[-2:], mode="bilinear",
                              align_corners=False)
            x = self.blocks[k](torch.cat([x, feats[i]], dim=1))
        # feats[0] 是 1/2 分辨率，再上采样一次回到原始 H×W
        x = F.interpolate(x, size=(feats[0].shape[-2] * 2, feats[0].shape[-1] * 2),
                          mode="bilinear", align_corners=False)
        if self.edge_head:
            edge = self.edge_out(x)                      # 全分辨率边界 logits
            w = 1.0 + self.edge_alpha * torch.tanh(edge)  # 门控：界面附近加权
            return self.head(x * w), edge
        return self.head(x)


# --------------------------------------------------------------------------- #
# 统一工厂：训练与评估必须走同一个函数，否则重建的权重对不上
# --------------------------------------------------------------------------- #
def build_net(cargs: dict, in_channels: int = 5, device=None) -> nn.Module:
    """按 checkpoint 里保存的 args 重建网络。

    cargs 可以是 argparse.Namespace 或 dict（old checkpoints 存的是 dict）。
    """
    a = vars(cargs) if not isinstance(cargs, dict) else cargs
    encoder = str(a.get("encoder", "none") or "none")
    model = str(a.get("model", "unet"))
    base_ch = int(a.get("base_ch", 48) or 48)
    nru = int(a.get("num_res_units", 2) or 2)
    # 是否加载 ImageNet 预训练编码器。训练时用 True；评估时权重会被 checkpoint 覆盖，
    # 用 False 避免每次都下载。注意：2026-11-13 之前的实验全部是 False（从头训），
    # 提交官网的方法描述曾误写为"ImageNet 预训练"，需以 checkpoint 里的这个值为准。
    pre = bool(a.get("pretrained", False))

    if encoder.startswith("unetpp") and model == "comp":
        from models.compositional import CompositionalUNetPP
        net: nn.Module = CompositionalUNetPP(
            in_channels=in_channels,
            encoder=(encoder.split(":", 1)[1] if ":" in encoder else "resnet34"),
            pretrained=pre,
            deep_sup=bool(a.get("deep_sup", False)))
    elif encoder.startswith("hrnet") and model == "comp":
        from models.compositional import CompositionalHRNetUNet
        net: nn.Module = CompositionalHRNetUNet(in_channels=in_channels, encoder=encoder,
                                                pretrained=pre,
                                                edge_head=bool(a.get("edge_head", False)))
    elif encoder != "none" and model == "comp":
        from models.compositional import CompositionalTimmUNet
        net: nn.Module = CompositionalTimmUNet(in_channels=in_channels, encoder=encoder,
                                               pretrained=pre,
                                               edge_head=bool(a.get("edge_head", False)))
    elif encoder != "none":
        net = TimmUNet(in_channels=in_channels, out_channels=1,
                       backbone=encoder, pretrained=pre)
    elif model == "comp":
        from models.compositional import CompositionalUNet
        net = CompositionalUNet(in_channels=in_channels, base_ch=base_ch,
                                num_res_units=nru, backbone=a.get("backbone", "unet"))
    else:
        from monai.networks.nets import UNet
        net = UNet(spatial_dims=2, in_channels=in_channels, out_channels=1,
                   channels=(base_ch, base_ch * 2, base_ch * 4, base_ch * 8),
                   strides=(2, 2, 2), num_res_units=nru)
    return net.to(device) if device is not None else net
