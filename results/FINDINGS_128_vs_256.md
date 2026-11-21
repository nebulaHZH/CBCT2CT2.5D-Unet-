# 分辨率 vs 方法：CBCT→CT 的 2×2 分解

> 数据：SynthRAD2025 Task2（脑 17 / 盆 19 = 36 例 test，模型训练时从未见过）
> 口径：统一 256×256 网格（128 的预测上采样到 256），与同一张 256 GT 比较
> 生成：2026-10-27　详见 `experiments/2026-10-27_128vs256_fixed/RECORD.md`

---

## 一句话结论

在同一个 test 36 例上：

- **换方法**（两阶段 latent diffusion → 单阶段回归 UNet，同为 128）：全卷 PSNR **+4.39 dB**，体内 MAE **−112.8 HU（−53%）**
- **提分辨率**（UNet，128→256）：全卷 PSNR **+0.29 dB**，体内 MAE **−5.7 HU**

**方法解释了约 94% 的差距，分辨率只占约 6%。**

---

## 2×2 表（统一 256 网格，test 36）

| 分辨率 | 方法 | 全卷 PSNR | 全卷 SSIM | 全卷 MS-SSIM | 体内 PSNR | 体内 MAE (HU) |
|---:|---|---:|---:|---:|---:|---:|
| 128 | latent diffusion（两阶段） | 26.70 | 0.852 | 0.837 | 24.69 | 212.8 |
| **128** | **UNet（单阶段）** | **31.09** | **0.898** | **0.908** | **29.08** | **100.0** |
| **256** | **UNet（单阶段）** | **31.37** | **0.911** | **0.917** | **29.37** | **94.3** |
| 256 | latent diffusion | —（未做） | — | — | — | — |

native 口径（各自在自己网格上算）供参考：

| 分辨率 | 方法 | 全卷 PSNR | 体内 MAE (HU) |
|---:|---|---:|---:|
| 128 | diffusion | 26.63 | 213.8 |
| 128 | UNet | 31.10 | 99.7 |
| 256 | UNet | 32.16 | 94.3 |

两种口径的结论一致；差异在于 native 口径会给 128 一点"便宜的分数"（它的 GT 是
降采样来的，高频被抹掉），所以 **跨分辨率比较必须以统一网格为准**。

---

## 为什么这个分解重要

此前 `experiments/2026-10-26_UNet256_15k` 的结论是：

> "确认：128×128 降采样是「图像糊 + HU 误差大」的主要原因之一。"

**这个归因是错的。** 那次对比的是「128 扩散」 vs 「256 UNet」——分辨率和方法
两个变量同时变。补上「128 UNet」这一格后，差距被拆开：

```
128 diffusion  →  128 UNet   :  +4.39 dB   ← 方法（主因）
128 UNet       →  256 UNet   :  +0.29 dB   ← 分辨率（次要）
```

对论文的含义：

1. 「把图放大」不是一个可讲的方法学贡献，**不要再把它写成主要创新**。
2. 「单阶段直接回归优于两阶段 latent diffusion」现在有干净证据：同分辨率、同数据、
   同划分、同评估。
3. 128 的像素数只有 256 的 1/4，推理便宜 4 倍，代价不到 0.3 dB —— 这是 discussion
   里可以讲的部署收益。
4. 盆腔上 128 与 256 已经打平（统一网格下 128 甚至 +0.07 dB），脑上 256 有真实
   优势（−0.68 dB）。**分辨率的需求是解剖相关的**，这也是比"统一提到 256"更有意思的
   一个观察点。

---

## 扩散到底输在哪：两个诊断（重要）

如果只看 PSNR/MAE，很容易得出"扩散不如 UNet"。**这个结论不能用**——两个诊断说明问题
出在这个扩散实现本身，而不是"扩散这一类方法"。

### 诊断 1：扩散连感知指标都没赢

LPIPS（统一 256 网格，越低越好）：

| 模型 | BRAIN | PELVIS | ALL |
|---|---:|---:|---:|
| UNet256 | **0.0781** | **0.1331** | **0.1071** |
| UNet128 | 0.1169 | 0.1968 | 0.1591 |
| Diffusion128 | 0.1338 | 0.1924 | 0.1647 |

经典的"回归 vs 扩散"权衡是：**回归赢 PSNR/MAE，扩散赢 LPIPS/FID**。
这里扩散**两边都输**（盆腔上仅以 0.1924 vs 0.1968 略微领先 128 UNet）。
说明它不是"用保真度换感知质量"，而是**整体偏弱**——审稿人会立刻抓住这一点。

### 诊断 2：它比自己 VAE 的天花板低了 10 dB

`stage1_recon_v4_final`（VQ-VAE 单独重建 CT）：

| 部位 | PSNR | MAE (HU) |
|---|---:|---:|
| BRAIN | 37.14 | 47.3 |
| PELVIS | 40.56 | 27.8 |

即**两阶段流程的架构上限约 47 HU**，而扩散实际输出 **213 HU**，差了 4.5 倍。
扩散采样丢掉了 VAE 本可以保住的大部分信息——这是"没训好 / 条件太弱 / latent 尺度不匹配"
的症状，而不是扩散方法论的固有缺陷。（注：VAE 版本与 stage2 权重需再核对。）

### 诊断 3：采样公式被排除（负结果，已实测）

曾怀疑祖先采样的均值公式写错（`models/lvdm/vdm.py::sample_p_s_t` 里看似把
α_t/α_s 写成了 α_s/α_t）。**实测证明原实现与标准后验完全等价**：代码用的
`c = 1 - e^{γ_s-γ_t}` 并不等于 `1 - σ_s²/σ_t²`，两者差 α_t²/α_s²，恰好抵消。

- 系数数值对比：两式差 ≤ 7e-16
- 端到端（2 例、200 步、eta=1.0）：指标差在 1e-5 量级

→ **扩散偏弱不是采样公式造成的**，这条路已排除，不要再花时间。

### 这两条诊断意味着什么

- **不能写"扩散不如 UNet"**。正确表述是：*在我们复现的这套两阶段 latent diffusion 上，
  单阶段回归在保真度与感知指标上同时占优；该扩散实现显著低于其自身 VAE 重建上限。*
- 想把它写成优点，必须先证明扩散已经调到最好；否则就是"打赢了一个坏基线"。

---

## 必须写进论文的 caveat

1. **256 UNet 的选择过程见过 test**：它的 `best.pt` 在旧 72 例上选，其中包含这 36 例；
   128 UNet 的 test 完全没参与选择。方向**偏向 256**，所以"分辨率 +0.29 dB"是上界。
2. **扩散 256 缺失**：表格右下角没做（需要重训 256 扩散，成本高）。2×2 缺一格，
   但"方法 ≫ 分辨率"的结论只依赖已有的三格。
3. **test 只有 36 例**：逐例配对 Wilcoxon 显著（PSNR p=0.0015，MAE p=0.0002），
   但绝对数值需要扩展到 3-fold CV 才稳。
4. **扩散版是旧流程的产物**（200 步采样、VQ-VAE 瓶颈），不是"最好的扩散"。
   审稿人可能质疑"你把扩散做弱了"。这一点必须用同分辨率、同数据、同 tuning 预算来回应，
   否则结论会被读成"我们没把扩散调好"。

---

## 复现命令

```powershell
# 1) 固定划分（一次）
python scripts/make_split.py --cache_dir ../CBCT2CT_2.5D/data/real_cache256 \
  --out splits/seed42_288_36_36.json

# 2) 训练 128（256 同理，改 cache_dir 与 spatial_size）
python -u train_unet.py --cache_dir ../CBCT2CT_2.5D/data/real_cache128vol \
  --spatial_size 128 --split_file splits/seed42_288_36_36.json \
  --num_steps 15000 --batch_size 4 --num_workers 4 --eval_every 1500 \
  --base_ch 48 --num_res_units 2 --exp_name unet128_fixed

# 3) 评估（各自 test 36）
python scripts/eval_unet.py --cache_dir .../real_cache128vol --spatial_size 128 \
  --ckpt checkpoints/unet128_fixed/best.pt --split_file splits/seed42_288_36_36.json \
  --subset test --out eval_results/FIXED_UNet128_TEST36

# 4) 统一网格对比（把扩散版也纳入）
python scripts/eval_common_grid.py --ref eval_results/FIXED_UNet256_TEST36 \
  --run "UNet256=eval_results/FIXED_UNet256_TEST36" \
  --run "UNet128=eval_results/FIXED_UNet128_TEST36" \
  --run "Diffusion128=../CBCT2CT_2.5D/eval_results/FULL72_D" \
  --out results/COMPARISON_COMMON_GRID_256.md
```

---

## 文件索引

| 文件 | 内容 |
|---|---|
| `results/COMPARISON_128_vs_256.md` | native 口径主表 + 配对检验 |
| `results/COMPARISON_COMMON_GRID_256.md` | 统一 256 网格主表 |
| `results/DIFF128_TEST36_native.md` | 扩散版 128 在 test 36 上的 native 口径 |
| `results/DIFF128_TEST36_upsampled256.md` | 扩散版 128 上采样到 256 的口径 |
| `experiments/2026-10-27_128vs256_fixed/RECORD.md` | 完整实验记录与协议细节 |
| `checkpoints/unet128_fixed/` | 128 权重 + val_history + test_metrics |
