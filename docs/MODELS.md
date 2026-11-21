# 模型权重清单与使用方法

> 最后更新：2026-11-10（HN/TH 配准版仍在训练，表里标 *待填*）
> ⚠️ 最重要的提醒：**本项目的指标有两把尺子**——"未配准 GT"和"配准后 GT"，
> 两者相差 17–28 HU。任何数字必须注明用的是哪把，否则结论全错。

---

## 1. 命名规则

`{部位}_{配方}[_reg]`

| 片段 | 含义 |
|---|---|
| `AB` / `HN` / `TH` | 部位：腹部 / 头颈 / 胸部 |
| `comp` | 成分分解头（CompositionalUNet） |
| `perc` | 加了 VGG-19 感知损失 + SSIM |
| `enc34` | 预训练 ResNet34 编码器 |
| `w1` | `soft_tissue_weight=1.0`（默认 2.0 的那版不带 w1） |
| `_reg` | **在形变配准后的训练集上训练**（其余都是在原始未配准数据上训练） |

---

## 2. 权重清单

### 2.1 AB（腹部）

| checkpoint | 训练数据 | 未配准 GT | 配准 GT | 说明 |
|---|---|---:|---:|---|
| `AB_v2aug` | 原始 | 96.5 | — | 最早的裸 UNet 基线 |
| `AB_comp_perc` | 原始 | 102.3 | — | 成分 + 感知，历史最好单模型 |
| `AB_comp_perc_enc34` | 原始 | 96.9 | 68.7 | + 预训练编码器（w=2.0） |
| `AB_comp_enc34_w1` | 原始 | 95.3 | 67.6 | + 预训练编码器（w=1.0） |
| **`AB_reg_w1`** | **配准** | — | **56.4** | **当前最好，推荐使用** |

### 2.2 HN（头颈）

| checkpoint | 训练数据 | 未配准 GT | 配准 GT | 说明 |
|---|---|---:|---:|---|
| `HN_comp_perc` | 原始 | 110.1 | 89.9* | *仅 12/26 例 |
| **`HN_reg_w1`** | **配准** | — | **61.1** | 推荐使用 |

### 2.3 TH（胸部）

| checkpoint | 训练数据 | 未配准 GT | 配准 GT | 说明 |
|---|---|---:|---:|---|
| `TH_comp` | 原始 | *待填* | *待填* | |
| **`TH_reg_w1`** | **配准** | — | **53.7** | 推荐使用 |

### 2.4 三部位汇总（配准训练 + 配准 GT，即当前最好）

| 部位 | PSNR | MAE | 对应 checkpoint |
|---|---:|---:|---|
| AB | 32.37 | 56.4 | `AB_reg_w1` |
| HN | 31.68 | 61.1 | `HN_reg_w1` |
| TH | 32.98 | 53.7 | `TH_reg_w1` |
| **平均** | **32.34** | **57.1** | 单模型、无集成、无 TTA |

对照排行榜（Task 2，公开 test）：第 4 名 53.6，第 5 名 62.7，第 3 名 53.1。
该成绩**未提交官方**，仅本地自建 split + ANTs SyN 配准复现，官方数值会与此有差异。

---

## 3. 每个 checkpoint 内部存了什么

`torch.save({"model_state_dict", "step", "psnr_body", "mae_body_hu", "args", "ema_decay"})`

- `args` 里保存了完整训练参数，**重建网络必须靠它**（`encoder`、`model`、`base_ch` 等）。
- 因此不要手工 `UNet(...)` 再造，用统一工厂：

```python
import torch
from models.enc_unet import build_net

ck = torch.load("checkpoints/AB_reg_w1/best.pt", map_location="cpu", weights_only=False)
net = build_net(ck["args"], in_channels=5)      # 自动识别 encoder / comp / 普通 UNet
net.load_state_dict(ck["model_state_dict"])
net.eval()
```

---

## 4. 三种使用方式

### 4.1 在缓存上评估（最快，用于对比实验）

```powershell
python scripts/ensemble_eval.py --cache_dir <cache> --split_file splits/seed42_2025_AB.json ^
  --subset test --models "m=checkpoints/AB_reg_w1/best.pt" --tta_mode none ^
  --out eval_results/<名字>
```

**cache 必须和训练时一致**：`AB_reg_w1` / `HN_reg_w1` / `TH_reg_w1` 用 `cache256_reg`，
其余用 `cache256`。用错尺子数字会差 20+ HU。

### 4.2 多模型集成 + TTA

```powershell
python scripts/ensemble_eval.py ... --models "a=..." "b=..." --tta_mode none|flip|fliph|d4
```
实测结论：TTA 对本任务无效（三种模式全部持平或变差），集成有一定收益。

### 4.3 从原始 .mha 出预测（官方提交用）

```powershell
python scripts/predict_native.py --src <病例目录> --out <输出目录> ^
  --ckpt "AB=checkpoints/AB_reg_w1/best.pt" ^
  --ckpt "HN=checkpoints/HN_reg_w1/best.pt" ^
  --ckpt "TH=checkpoints/TH_reg_w1/best.pt"
```
输入布局：`<src>/<病例ID>/cbct.mha` 与 `mask.mha`；输出 `<out>/<病例ID>.nii.gz`，
保留原始 spacing/origin/direction（已验证与输入逐位一致）。

---

## 5. 推理全流程（缓存版）

1. 读 `.npy` 缓存 → `(3, D, 256, 256)` = [cbct, ct, mask]，存**原始 HU**
2. CBCT 逐体积 min-max 归一化、乘 mask
3. CT 固定窗 `[-1024, 3071]` 归一化
4. 逐层取 5 层窗（中心 ±2），滑窗送入 256×256 的 2D 网络
5. 输出 clamp 到 [0,1]，乘 4095−1024 转回 HU
6. 指标只在 `mask>0` 内计算

代码位置：`scripts/volume_infer.py`（唯一实现，训练内验证与最终评估共用）。

---

## 6. 两个必须记住的坑

1. **两把尺子**。训练数据配准与否、评测 GT 配准与否，是四个组合。只有"训练配准 + 评测配准"
   和官方口径接近。比较任何两个数之前先确认尺子。
2. **TTA 无效**。别在推理时开 TTA，实测全部无效或变差（模型训练时已有翻转增广）。
