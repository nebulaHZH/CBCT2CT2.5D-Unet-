# 3D GAN 上云执行清单（copy-paste 级）

> 目标：在 A100 40 GB（或 4090 24 GB）上复现"3D GAN + 分割先验"路线，把 AB/HN/TH 的
> 官方口径 MAE 从 94–98 HU 压到 65 以下，对标冠军 48.3。
> 所有脚本都在本仓库，已本地冒烟验证；这里只列云端要跑的命令。

## 0. 环境

```bash
conda create -n synth3d python=3.10 -y && conda activate synth3d
pip install torch==2.4.0 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install monai timm simpleitk numpy scipy tqdm matplotlib
# 代码
git clone <本仓库> CBCT2CT_UNet && cd CBCT2CT_UNet
```

## 1. 数据（上传一次即可）

本地已经建好两份缓存，上传到云盘同路径：

| 缓存 | 内容 | 大小 |
|---|---|---|
| `cache256/train/n5/{AB,HN,TH}/*.npy` | 256×256、1.75 mm，训练用 | ~48 GB |
| `cache1mm384/train/n5/AB/*.npy` | 384×384、1 mm（仅 AB） | ~35 GB |

```bash
# 本地打包（示例）
tar -czf cache256.tgz cache256/train/n5
# 云端解压到 D:/.../SynthRAD2025_Task2/ 对应位置
```

若只在云上跑 3D GAN，还需要 `splits/seed42_2025_{AB,HN,TH}.json`（随仓库）。

## 2. 先复现 2.5D 基线（1 次，约 3 h/部位）

```bash
python -u train_unet.py --cache_dir $CACHE --spatial_size 256 \
  --split_file splits/seed42_2025_AB.json --anatomy AB --in_channels 5 \
  --num_steps 6000 --lr 2e-4 --model comp --base_ch 64 --num_res_units 2 \
  --hf_weight 0.15 --ms_weight 0.3 --ce_weight 0.1 \
  --perc_weight 0.02 --ssim_weight 0.1 --augment_mode v2 --exp_name AB_comp_perc

python scripts/eval_unet.py --cache_dir $CACHE --ckpt checkpoints/AB_comp_perc/best.pt \
  --split_file splits/seed42_2025_AB.json --subset all --only_anatomy AB \
  --out eval_results/SR2025_AB_perc_ALL

python -u scripts/train_refiner.py --cache_dir $CACHE \
  --sct_dir eval_results/SR2025_AB_perc_ALL/volumes \
  --split_file splits/seed42_2025_AB.json --num_steps 6000 --exp_name AB_refiner
```

本地的对应数字（用于核对云端环境是否一致）：AB 97.9 HU、HN 93.2 HU、TH 93.9 HU。

## 3. 3D GAN 训练

生成器 + 3D PatchGAN 已在 `train3d.py` 里（`--adv_weight`）：

```bash
# A100：patch 32×128×128，batch 4，60k 步
python -u train3d.py --cache_dir $CACHE \
  --split_file splits/seed42_2025_AB.json --anatomy AB \
  --num_steps 60000 --batch_size 4 --num_workers 8 --lr 1e-4 \
  --patch_z 32 --patch_xy 128 --base_ch 48 \
  --adv_weight 0.05 --d_lr 5e-5 --eval_every 2000 --exp_name AB_3dgan

# 4090（24 GB）：patch 24×96×96，batch 2
python -u train3d.py ... --patch_z 24 --patch_xy 96 --batch_size 2 --num_steps 80000
```

注意：
- 先不加对抗（`--adv_weight 0`）训 20k 步做初始化，再带 `--adv_weight 0.05` 续训，更稳；
- 判别器学习率用生成器的一半；
- 每 2000 步的全卷 3D 滑窗验证会打印 body PSNR/MAE，盯住 MAE 是否下降。

## 4. 评估（必须用官方口径）

```bash
python scripts/eval_official_protocol.py --mode grid   --anat AB --pattern "AB_3dgan" --out eval_results/OFFICIAL_3dgan.json
python scripts/eval_official_protocol.py --mode native --anat AB --pattern "AB_3dgan" --out eval_results/OFFICIAL_3dgan_native.json
python scripts/diagnose_error.py --ablation AB --pattern "AB_3dgan"   # 逐组织/逐距离
```

## 5. 验收与推进

| 里程碑 | 判据 | 决策 |
|---|---|---|
| M1 | AB val MAE ≤ 85（3D GAN，60k 步） | 继续 HN/TH |
| M2 | 三部位 ≤ 75 | 加分割判别器、感知损失 |
| M3 | 三部位 ≤ 65 | 集成 + TTA + 更长训练，对标 48.3 |

如果 M1 都到不了（60k 步仍 >90），说明 3D GAN 在这个数据规模上不成立，论文就写"2.5D 已接近上限"的结论。

## 6. 成本

| 项 | 时间 | 成本（A100 约 $2/h） |
|---|---|---|
| 2.5D 复现（3 部位） | 9 h | $18 |
| 3D GAN（3 部位 × 60k 步） | 36–72 h | $72–144 |
| 调参/重跑 | 24 h | $48 |
| **合计** | 70–100 h | **$140–210** |
