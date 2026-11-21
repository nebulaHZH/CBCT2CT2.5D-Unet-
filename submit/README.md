# SynthRAD2025 Task 2 提交包

本目录是可直接构建成 Docker 镜像的提交包，实现 CBCT → sCT，按 `region` 路由到三个
部位专用模型（AB / HN / TH），全部为"配准数据训练"的 2.5D 成分分解模型。

## 目录

```
submit/
├── Dockerfile          # 基于 pytorch 2.4 + CUDA 12.1
├── requirements.txt    # timm / SimpleITK / evalutils
├── .env                # TASK_TYPE=cbct
├── base_algorithm.py   # 官方模板（原样复制，不要改）
├── process.py          # 入口：实现 predict()
├── algorithm.py        # 模型定义 + 推理流程（自包含，只依赖 torch/timm/SimpleITK）
└── models/
    ├── AB.pt           # checkpoints/AB_reg_w1/best.pt
    ├── HN.pt           # checkpoints/HN_reg_w1/best.pt
    └── TH.pt           # checkpoints/TH_reg_w1/best.pt
```

## 推理流程（必须与训练一致）

1. CBCT 逐体积 min-max 归一化，乘 body mask
2. 每层双线性缩放到 256×256
3. 取 5 层窗（中心 ±2）滑窗，2D 前向
4. 成分分解：softmax(4 类 logits) × 可学习物理锚点 + 限幅残差
5. clamp 到 [0,1]，转回 HU（×4095 −1000...实际是 ×4095 −1024）
6. 双线性还原到原始层尺寸，`CopyInformation` 保留 spacing/origin/direction

## 本地验证（不需要 Docker）

```powershell
python -c "import sys; sys.path.insert(0,'submit'); from algorithm import SctPredictor; \
p=SctPredictor({'AB':'submit/models/AB.pt'}); import SimpleITK as sitk; \
o=p.run(sitk.ReadImage('病例/cbct.mha'), sitk.ReadImage('病例/mask.mha'),'AB'); \
print(o.GetSize(), o.GetSpacing())"
```

已验证：输出尺寸/间距与原图一致；与训练时缓存路径的预测相差 7–9 HU（p95 ~33），
差异来自"原生 → 256 → 原生"多了一次重采样，属于预期。

## 构建产物（已验证）

| 项 | 值 |
|---|---|
| 镜像 | `synthrad2025-task2:cpu`，2.83 GB |
| 上传包 | `dist/synthrad2025-task2.tar.gz`，**0.68 GB**（OCI 格式，`docker load` 可回读） |
| 底座 | `python:3.11-slim` + CPU 版 torch 2.4.0（GPU 非必需） |
| 单例耗时 | **32 s**（本机 CPU），限制是 15 min |
| 几何 | 输出与输入逐位一致（尺寸/间距/原点/方向） |
| 一致性 | 与训练路径预测相差 **5.0 HU**（p95 22.6） |

## 构建与导出

```powershell
cd D:\0_docs\huhengzhang\code\CBCT2CT_UNet\submit
docker build -t synthrad2025-task2:cpu .
docker save -o dist\synthrad2025-task2.tar synthrad2025-task2:cpu
# 用 Python gzip（Windows 没有 gzip 命令）
python -c "import gzip,shutil;f=open('dist/synthrad2025-task2.tar','rb');g=gzip.open('dist/synthrad2025-task2.tar.gz','wb',6);shutil.copyfileobj(f,g,1<<24)"
```

```powershell
# 构建与导出命令

## 上传到 grand-challenge

1. 先建算法条目：https://grand-challenge.org/algorithms/create/
2. 在算法页上传 `dist/synthrad2025-task2.tar.gz`
3. 回到挑战赛提交页（Post-challenge Task 2 - CBCT），选择该算法提交
4. 平台在 16 GB T4 上运行，15 分钟内出结果并更新榜单

## 已知差异与限制

- **两把尺子**：本模型在"配准后的训练集"上训练，评测也应对应配准后的 GT。
  官方 test 的 GT 由主办方用 Elastix 配准，与我们本地用的 ANTs SyN 不同，
  官方分数会与本地的 56.4 / 61.1 / 53.7 有出入（经验上 ±5 HU）。
- **网格**：官方在原生 1×1×3 mm 上算，本地缓存是 256×256，提交后分数通常会略差。
- **长宽比**：本包沿用训练的"压成正方形"做法（451×450 会被压扁），
  几何保真度指标可能受影响。
- 三个模型是单模型，未做五折集成。
