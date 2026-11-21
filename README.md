# CBCT2CT-UNet

**单阶段、直接监督的 CBCT→CT 合成**（独立实现，与两阶段 latent-diffusion 版本完全解耦）。

---

## 这个项目是什么

| | 本项目（UNet） | 另一个项目（latent diffusion） |
|---|---|---|
| 方法 | 单阶段像素空间回归 | 两阶段：VQ-VAE + Latent VDM |
| 模型 | MONAI UNet，约 640 万参数 | UViT 约 4900 万参数 + 两个 VQ-VAE |
| 推理 | **单次前向** | 200 步扩散采样 |
| 训练 | **一次** | 三次（CT VQ-VAE / CBCT VQ-VAE / 扩散） |
| 分辨率 | **256×256** | 128×128 |

两者共用同一份数据划分（seed 42，288 训练 / 72 验证）与同一套评估口径，因此指标可直接对比。

---

## 目录结构

```
CBCT2CT-UNet/
├── train_unet.py                # 训练（按 split 文件取数、全卷验证）
├── data/
│   ├── synthrad2025.py          # 数据集（SynthRad2025 / CachedVolDataset）
│   └── prepare_real_cache.py    # 构建 256 缓存
├── scripts/
│   ├── make_split.py            # 生成固定 train/val/test 划分（288/36/36）
│   ├── volume_infer.py          # 全卷推理+指标（训练内验证与评估共用唯一实现）
│   ├── eval_unet.py             # 按 split 子集做全卷评估
│   ├── compare_runs.py          # 多 run 对比表 + 逐例配对检验
│   ├── formal_metrics.py        # 双口径 × PSNR/SSIM/MS-SSIM/MAE
│   ├── whole_mae.py             # 全卷 MAE（论文口径）
│   └── vis_compare_models.py    # 与扩散版/GT 的目视对比图
├── splits/
│   └── seed42_288_36_36.json    # 固定划分
├── configs/
│   └── run_train_256.bat        # 历史 256 结果的完整命令（旧协议）
├── experiments/
│   └── 2026-10-27_128vs256_fixed/  # 本次对照实验记录
└── results/
    ├── RESULTS.md               # 旧协议下的指标
    ├── LATEST_RESULTS.md        # 最新结果摘要
    └── COMPARISON_128_vs_256.md # 同协议 128 vs 256 对照
```

---

## 环境

```
Python 3.10, PyTorch (CUDA), MONAI, SimpleITK, numpy, tqdm, matplotlib
```

实测在 **Quadro P4000 8GB** 上完成训练。

---

## 数据准备

```powershell
# 从原生分辨率体积构建 256 缓存（本次使用的是 n_slices=5）
python data/prepare_real_cache.py --n_slices 5 --spatial_size 256
```

缓存结构：`{cache_dir}/train/n5/{BRAIN,PELVIS}/<受试者ID>.pt`，
每例含 `cbct / ct / mask`，形状 `(D, 256, 256)`，**存的是原始 HU**（归一化在 dataloader 内完成）。

> ⚠️ 缓存约 **37 GB / 360 例**，不能整体预载进内存（本机 31.7 GB），必须用多进程加载。

---

## 训练

**第一步：生成固定划分**（只需一次，可复现）

train 288 / val 36 / test 36，从旧的 72 例验证集里对半切出 test，
所以 train 与旧划分完全一致。

```powershell
python scripts/make_split.py ^
  --cache_dir ../CBCT2CT_2.5D/data/real_cache256 ^
  --out splits/seed42_288_36_36.json
```

**第二步：训练**

```powershell
python -u train_unet.py ^
  --cache_dir ../CBCT2CT_2.5D/data/real_cache256 --spatial_size 256 ^
  --split_file splits/seed42_288_36_36.json --in_channels 5 ^
  --batch_size 4 --num_workers 4 --seed 42 ^
  --num_steps 15000 --lr 2e-4 --weight_decay 1e-4 --warmup_steps 500 ^
  --eval_every 1500 --log_every 500 --soft_tissue_weight 2.0 ^
  --base_ch 48 --num_res_units 2 ^
  --checkpoint_dir checkpoints --exp_name unet256_fixed
```

128 对照只改两处：`--cache_dir .../real_cache128vol --spatial_size 128`。

实测：**约 1.4–2.0 s/step，15000 步约 7–8 小时**（256，`num_workers=4`、batch 4）；
128 约 0.65 s/step，2.7 小时左右。
`num_workers=0` 时会退化成纯 I/O 瓶颈（GPU 利用率仅 2%，约 3.2 s/step）。

关键参数：

| 参数 | 作用 |
|---|---|
| `--split_file` | 固定划分；**不再支持按比例随机切**（旧的 `--val_ratio` 已弃用并被忽略） |
| `soft_tissue_weight` | 软组织（\|CT\|<100 HU）体素在 L1 里的权重，2.0 |
| `--preload` | 把训练集预载进内存（仅小缓存可用，256 缓存不要开） |
| `base_ch` / `num_res_units` | 模型宽度 / 残差块数 |

训练内验证走 **全卷推理**（`scripts/volume_infer.py`），与最终报告口径一致；
`best.pt` 只在 val 36 上选，test 只在训练结束时评估一次。

---

## 评估

```powershell
# 1) 在固定子集上做全卷推理，产出 sct/gt/mask .npy + metrics.{csv,json}
python -u scripts/eval_unet.py ^
  --cache_dir ../CBCT2CT_2.5D/data/real_cache256 --spatial_size 256 ^
  --ckpt checkpoints/unet256_fixed/best.pt ^
  --split_file splits/seed42_288_36_36.json --subset test ^
  --batch_size 8 --out eval_results/FIXED_UNet256_TEST36

# 2) 双口径 + MS-SSIM（离线，读第 1 步的 .npy）
python -u scripts/formal_metrics.py --dirs eval_results/FIXED_UNet256_TEST36

# 3) 全卷 MAE（论文口径）
python -u scripts/whole_mae.py "UNet256=eval_results/FIXED_UNet256_TEST36"

# 4) 多 run 对比 + 逐例配对检验 -> results/COMPARISON_*.md / .csv
python -u scripts/compare_runs.py ^
  --run "UNet256=eval_results/FIXED_UNet256_TEST36" ^
  --run "UNet128=eval_results/FIXED_UNet128_TEST36" ^
  --out results/COMPARISON_128_vs_256.md

# 5) 目视对比
python -u scripts/vis_compare_models.py ^
  --unet eval_results/FIXED_UNet256_TEST36 --diff <扩散版体积目录> ^
  --data_root <数据集根> --subjects 2BA049 2PC060 --out eval_results/vis_models
```

> ⚠️ `eval_unet.py` 必须遍历**全部层**（训练内评估只取每例中间窗，两者不可比）。

---

## 实现要点（踩过的坑）

1. **缓存存原始 HU**，dataloader 内才做归一化（CT 用固定窗 `[-1024,3071]`，CBCT 用逐体积 min-max）。评估脚本必须复现这一步，否则指标会是天文数字。
2. **分辨率是关键**：原生约 289×291（脑）/ 430×327（盆腔），降到 128 会损失 2.3–3.4 倍线性分辨率，细节**在输入端就已丢失**，任何模型都补不回来。256 把损失降到 1.1–1.7 倍。
3. **评估不能多进程**：256 缓存单例约 100 MB，`num_workers>0` 的验证集加载器曾因内存压力导致 worker 被系统杀掉，进而中断训练。本项目已把评估固定为单进程，并对评估加了异常保护。
4. **长宽比**：当前仍是 `F.interpolate` 强制成正方形，盆腔（430×327）会被各向异性压扁——**这是已知缺陷，见"后续改进"**。

---

## 已知限制

- 与论文**方法不同**（论文是两阶段 latent diffusion），指标不能直接当作"复现结果"陈述
- 分辨率与模型两项是同时改的，**各自贡献尚未拆开**（缺一个 128 的 UNet 对照）
- 仍是 2.5D（5 层上下文），非真 3D
- 强制成正方形导致长宽比畸变
