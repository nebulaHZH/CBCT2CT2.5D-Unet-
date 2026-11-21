# -*- coding: utf-8 -*-
"""algorithm.py — self-contained inference for the SynthRAD2025 submission container.

No dependency on the training repo: only torch / timm / SimpleITK / numpy.
Loads three checkpoints (AB / HN / TH) and routes by `region`.

Pipeline must match training exactly:
  1. per-volume min-max normalisation of CBCT, times body mask
  2. bilinear resize of every slice to 256x256
  3. 5-slice windows (centre +-2), 2D forward
  4. clamp to [0,1], map back to HU (x4095 - 1024)
  5. bilinear resize back to the original slice size, copy geometry
"""
from __future__ import annotations

import pathlib
from typing import Dict, List

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except Exception:                                    # pragma: no cover
    timm = None

HU_MIN, HU_MAX = -1024.0, 3071.0
HU_RANGE = HU_MAX - HU_MIN
# CBCT 输入的固定归一化窗，必须与训练时 cbct_range.json 完全一致
CBCT_LO, CBCT_HI = -1024.0, 1500.0
SIZE = 256
N_SLICES = 5
ANCHOR_HU = (-1000.0, -90.0, 40.0, 650.0)


# --------------------------------------------------------------------------- #
# network (mirror of models/enc_unet.py::TimmUNet)
# --------------------------------------------------------------------------- #
def _replace_first_conv(module: nn.Module, in_ch: int) -> bool:
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d) and child.in_channels == 3:
            w = child.weight.data
            w1 = w.mean(dim=1, keepdim=True) * (3.0 / in_ch)
            new = nn.Conv2d(in_ch, child.out_channels, child.kernel_size, child.stride,
                            child.padding, child.dilation, child.groups,
                            bias=child.bias is not None)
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
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            g = 32
            while g > 1 and c % g != 0:
                g //= 2
            new = nn.GroupNorm(g, c, eps=child.eps, affine=True)
            with torch.no_grad():
                new.weight.fill_(1.0); new.bias.zero_()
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

    def forward(self, x):
        x = F.silu(self.norm1(self.conv1(x)))
        return F.silu(self.norm2(self.conv2(x)))


class TimmUNet(nn.Module):
    def __init__(self, in_channels: int = 5, out_channels: int = 1,
                 backbone: str = "resnet34",
                 decoder_channels: tuple = (256, 128, 64, 64, 32)):
        super().__init__()
        enc = timm.create_model(backbone, pretrained=False, features_only=True,
                                out_indices=(0, 1, 2, 3, 4))
        _replace_first_conv(enc, in_channels)
        _bn_to_gn(enc)
        self.encoder = enc
        chs = list(enc.feature_info.channels())
        ndec = min(len(chs), len(decoder_channels))
        chs = chs[:ndec]; dch = list(decoder_channels[:ndec])
        self.ndec = ndec
        self.reduce = nn.Conv2d(chs[-1], dch[-1], 1)
        self.blocks = nn.ModuleList(
            [_ConvBlock(dch[i + 1] + chs[i], dch[i]) for i in range(ndec - 2, -1, -1)])
        self.head = nn.Conv2d(dch[0], out_channels, 1)

    def forward(self, x):
        feats = self.encoder(x)[: self.ndec]
        x = self.reduce(feats[-1])
        for k, i in enumerate(range(self.ndec - 2, -1, -1)):
            x = F.interpolate(x, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.blocks[k](torch.cat([x, feats[i]], dim=1))
        x = F.interpolate(x, size=(feats[0].shape[-2] * 2, feats[0].shape[-1] * 2),
                          mode="bilinear", align_corners=False)
        return self.head(x)


class CompositionalTimmUNet(nn.Module):
    """backbone outputs 4 tissue logits + 1 residual; mu are learnable anchors."""

    def __init__(self, in_channels: int = 5, backbone: str = "resnet34",
                 residual_scale: float = 0.15):
        super().__init__()
        self.residual_scale = residual_scale
        self.backbone = TimmUNet(in_channels=in_channels, out_channels=5,
                                 backbone=backbone)
        self.mu = nn.Parameter(torch.tensor(
            [(h - HU_MIN) / HU_RANGE for h in ANCHOR_HU]))

    def forward(self, x):
        out = self.backbone(x)
        logits = out[:, :4]
        resid = torch.tanh(out[:, 4:5]) * self.residual_scale
        c = torch.softmax(logits, dim=1)
        mu = self.mu.view(1, -1, 1, 1)
        sct = (c * mu).sum(1, keepdim=True) + resid
        return torch.clamp(sct, 0.0, 1.0)


class UNetPP(nn.Module):
    """U-Net++ 嵌套密集跳连解码器（含可选的深监督头）。

    容器里必须完整重建结构，包括深监督头——否则 checkpoint 里的
    aux_heads.* 权重会因为缺键而加载失败。推理时只用主输出。
    """

    def __init__(self, in_channels: int = 5, out_channels: int = 5,
                 backbone: str = "resnet34",
                 dch: tuple = (64, 96, 128, 256, 512),
                 deep_sup: bool = False):
        super().__init__()
        enc = timm.create_model(backbone, pretrained=False, features_only=True,
                                out_indices=(0, 1, 2, 3, 4))
        _replace_first_conv(enc, in_channels)
        _bn_to_gn(enc)
        self.encoder = enc
        chs = list(enc.feature_info.channels())
        self.N = min(len(chs), len(dch))
        chs = chs[: self.N]
        self.dch = list(dch[: self.N])
        self.proj = nn.ModuleList([nn.Conv2d(chs[i], self.dch[i], 1) for i in range(self.N)])
        self.blocks = nn.ModuleDict()
        for j in range(1, self.N):
            for i in range(0, self.N - j):
                cin = sum(self.dch[i] for _ in range(j)) + self.dch[i + 1]
                self.blocks[f"{i}_{j}"] = _ConvBlock(cin, self.dch[i])
        self.head = nn.Conv2d(sum(self.dch[0] for _ in range(self.N)), out_channels, 1)
        self.deep_sup = deep_sup
        if deep_sup:
            self.aux_heads = nn.ModuleList(
                [nn.Conv2d(self.dch[0], out_channels, 1) for _ in range(self.N)])

    def forward(self, x):
        H, W = x.shape[-2:]
        feats = self.encoder(x)[: self.N]
        X = {(i, 0): self.proj[i](feats[i]) for i in range(self.N)}
        for j in range(1, self.N):
            for i in range(0, self.N - j):
                parts = [X[(i, k)] for k in range(j)]
                parts.append(F.interpolate(X[(i + 1, j - 1)], size=X[(i, 0)].shape[-2:],
                                           mode="bilinear", align_corners=False))
                X[(i, j)] = self.blocks[f"{i}_{j}"](torch.cat(parts, dim=1))
        out = self.head(torch.cat([X[(0, j)] for j in range(self.N)], dim=1))
        out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
        if not self.deep_sup:
            return out
        aux = [F.interpolate(self.aux_heads[j](X[(0, j)]), size=(H, W),
                             mode="bilinear", align_corners=False)
               for j in range(self.N)]
        return out, aux


class CompositionalUNetPP(nn.Module):
    """成分分解头 + U-Net++ 主干。"""

    def __init__(self, in_channels: int = 5, backbone: str = "resnet34",
                 residual_scale: float = 0.15, deep_sup: bool = False):
        super().__init__()
        self.residual_scale = residual_scale
        self.deep_sup = deep_sup
        self.backbone = UNetPP(in_channels=in_channels, out_channels=5,
                               backbone=backbone, deep_sup=deep_sup)
        self.mu = nn.Parameter(torch.tensor(
            [(h - HU_MIN) / HU_RANGE for h in ANCHOR_HU]))

    def _compose(self, out):
        logits = out[:, :4]
        resid = torch.tanh(out[:, 4:5]) * self.residual_scale
        c = torch.softmax(logits, dim=1)
        mu = self.mu.view(1, -1, 1, 1)
        return torch.clamp((c * mu).sum(1, keepdim=True) + resid, 0.0, 1.0)

    def forward(self, x):
        if self.deep_sup:
            out, _aux = self.backbone(x)
        else:
            out = self.backbone(x)
        return self._compose(out)


def build_net(cargs: dict, in_channels: int = 5) -> nn.Module:
    enc = str(cargs.get("encoder", "resnet34"))
    if enc.startswith("unetpp"):
        backbone = enc.split(":", 1)[1] if ":" in enc else "resnet34"
        return CompositionalUNetPP(in_channels=in_channels, backbone=backbone,
                                   deep_sup=bool(cargs.get("deep_sup", False)))
    return CompositionalTimmUNet(in_channels=in_channels, backbone=enc)


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
class SctPredictor:
    def __init__(self, weights: Dict[str, str], device: str | None = None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.nets: Dict[str, nn.Module] = {}
        # 同一个路径只加载一次：联合模型三个区域指向同一文件，避免三份内存
        loaded: Dict[str, nn.Module] = {}
        for key, path in weights.items():
            p = pathlib.Path(path)
            if not p.exists():
                print(f"[warn] checkpoint missing: {p}")
                continue
            rp = str(p.resolve())
            if rp in loaded:
                self.nets[key.upper()] = loaded[rp]
                continue
            ck = torch.load(str(p), map_location="cpu", weights_only=False)
            net = build_net(ck.get("args", {}))
            # 权重以 fp16 存储以缩小镜像，加载后转回 fp32（推理精度无损）
            sd = {k: (v.float() if v.dtype == torch.float16 else v)
                  for k, v in ck["model_state_dict"].items()}
            net.load_state_dict(sd)
            net = net.to(self.dev).eval()
            loaded[rp] = net
            self.nets[key.upper()] = net
            print(f"[load] {key} <- {p.name} (step={ck.get('step')})", flush=True)

    @staticmethod
    def _resize(arr: np.ndarray, mode: str) -> np.ndarray:
        t = torch.from_numpy(arr).float().unsqueeze(1)
        if mode == "nearest":
            t = F.interpolate(t, size=(SIZE, SIZE), mode=mode)
        else:
            t = F.interpolate(t, size=(SIZE, SIZE), mode=mode, align_corners=False)
        return t.squeeze(1).numpy()

    def _windows(self, vol: np.ndarray) -> torch.Tensor:
        D = vol.shape[0]
        half = N_SLICES // 2
        idx = [torch.clamp(torch.arange(z - half, z + half + 1), 0, D - 1) for z in range(D)]
        return torch.stack([torch.from_numpy(vol)[i] for i in idx])

    @torch.no_grad()
    def run(self, image: sitk.Image, mask: sitk.Image, region: str) -> sitk.Image:
        net = self.nets.get(region.upper()) or next(iter(self.nets.values()))
        cb = sitk.GetArrayFromImage(image).astype(np.float32)
        mk = (sitk.GetArrayFromImage(mask) > 0).astype(np.float32)
        D, H, W = cb.shape

        cb256 = self._resize(cb, "bilinear")
        mk256 = self._resize(mk, "nearest")
        # 与训练一致的**固定窗**归一化（CBCT 裁剪到 [CBCT_LO, CBCT_HI]）。
        # 之前用逐体积 min-max，同一个 HU 在不同病例里映射成不同输入值，
        # 强迫网络从上下文推断绝对尺度；BreizhCT（2.5D U-Net++，官方 53）用固定窗。
        cb01 = np.clip((cb256 - CBCT_LO) / (CBCT_HI - CBCT_LO), 0.0, 1.0) * mk256

        xs = self._windows(cb01)
        outs: List[torch.Tensor] = []
        for b0 in range(0, xs.shape[0], 8):
            xb = xs[b0:b0 + 8].to(self.dev)
            outs.append(net(xb).float().cpu())
        sct01 = torch.cat(outs)[:, 0].numpy()          # (D,256,256) in [0,1]
        # 体外必须是空气（HU_MIN），不能是 0：官方 MAE 算在**膨胀后**的体轮廓里，
        # 那一圈在 GT 中是空气（≈-1000 HU），若填 0 HU 会凭空产生 ~1000 HU 的误差，
        # 把 MAE 从 ~55 抬到 100+（实测 2 体素膨胀即可把 MAE 从 51 抬到 149）。
        pred_hu = sct01 * HU_RANGE + HU_MIN
        pred_hu = np.where(mk256 > 0, pred_hu, HU_MIN).astype(np.float32)

        back = F.interpolate(torch.from_numpy(pred_hu).float().unsqueeze(1),
                             size=(H, W), mode="bilinear", align_corners=False).squeeze(1).numpy()
        out = sitk.GetImageFromArray(back.astype(np.float32))
        out.CopyInformation(image)
        return out
