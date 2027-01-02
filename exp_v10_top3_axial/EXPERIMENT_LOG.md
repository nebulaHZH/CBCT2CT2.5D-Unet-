# Experiment Log — `exp_v10_top3_axial` (Fast Single-Axial `FullZ-SA-ConvNeXt-2.5D` Aimed at Top-3)

## Objective
Design, ablate, validate, and package a **fast, single-axial-only** (ZERO Coronal/Sagittal, ZERO 3D Blender) **Full-Volume-Aware 2.5D architecture (`FullZ-SA-ConvNeXt-2.5D`)** that:
1. Beats `v9_sa_axial` (`61.196 / 0.8093 / 4.896`) decisively and challenges/beats our 6-view + 3D Refiner `v9` (`val 58.630 / 0.8124 / 4.881`, `test 58.424 / 0.7977 / 5.631`).
2. Cuts inference latency dramatically (`~66 s` → **`< 20 s/case`** single model or `< 45 s/case` 5-fold 774-case ensemble) and removes all Coronal/Sagittal resampling blur and 3D Blender overhead.
3. Directly targets the two bottlenecks identified in `v9` official Preliminary Task 2 (`Rank 7/28`, `ex-HD95 Mean Pos = 6.0` beating Rank #5/#6!): **`HD95 = 5.71 mm [12]`** and **tail variance (`MAE ±17.60 HU`)**.

## Locked Baselines (Read-Only Reference)
| Model | Split | Views / 3D | MAE ↓ (HU) | PSNR ↑ (dB) | MS-SSIM ↑ | Zgrad ↓ | TS mDice ↑ | TS HD95 ↓ (mm) | OAR_mean ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v8_axial_val` | `val (78)` | 1A / None | `61.206` | `30.102` | `0.9598` | `47.39` | `0.8039` | `5.300` | `34.55` |
| `v9_sa_axial` (`exp92`) | `val (78)` | 1A / None | `61.196` | — | — | — | `0.8093` | `4.896` | — |
| `v8_blender_val` | `val (78)` | 3P / 3D | `59.820` | `30.353` | `0.9617` | `46.60` | `0.8053` | `5.194` | `34.61` |
| `v9_6view_val` (`exp94`) | `val (78)` | 6P / 3D | `58.630` | `30.410` | `0.9624` | `46.14` | `0.8124` | `4.881` | `31.83` |
| `v8_blender_test` | `test (78)` | 3P / 3D | `59.702` | `30.441` | `0.9589` | `45.66` | `0.7894` | `6.017` | `36.62` |
| `v9_6view_test` (`exp94`) | `test (78)` | 6P / 3D | `58.424` | `30.513` | `0.9596` | `45.16` | `0.7977` | `5.631` | `33.82` |
| **Official Preliminary `v9`** | **`n=9`** | **6P / 3D** | **`53.42±17.60 [8]`** | **`32.14±2.94 [4]`** | **`0.9629±0.023 [6]`** | — | **`0.8320±0.093 [6]`** | **`5.708±3.36 [12]`** | **`Rank 7/28 (7.2)`** |

## Hypothesis Matrix
- **H1 (`FullZ` Factorized 2D+1D Z-Context + Full-FOV `512×512`)**: Eliminates 4-tile chopping (`773/774` cases fit inside `512×512` natively!) and enables every 2D slice to attend to ALL slices of the entire volume via zero-init `CrossSliceZMixBlock` (depthwise 1D-Z Conv + global Z-Attention on pooled `(4,4)` tokens) with zero 3D convolutions.
- **H2 (3D Low-Frequency Scatter/Cupping Bias Aug + Spacing/Region FiLM)**: Attacks cross-center variance (`MAE ±17.60 HU` on Preliminary) and Center B/E outliers (`2ABE175 = 129.5 HU`).
- **H3 (`MAP-Shift` Misalignment-Aware L1 + `Hard-OAR` Balanced Multi-Scale Boundary Loss + 3D Z-Grad)**: Stops registration misalignment (1–3 mm) from blurring edges while boosting gradients on thin/small HD95-critical organs (ribs, aorta, trachea, vertebrae).
- **H4 (100% Data 5-Fold CV = `774` Cases)**: Unlocks `+25%` more training patients than our earlier 618-case models.

## Runs
| Run | Split | MAE ↓ | PSNR ↑ | MS-SSIM ↑ | Zgrad ↓ | Bone ↓ (bias) | Soft ↓ (bias) | Air ↓ (bias) | Lung ↓ (bias) | Fat ↓ (bias) | OAR_b ↓ | OAR_m ↓ | WEPL ↓ | TS mDice ↑ | TS HD95 ↓ | dt_s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp10_1b_fullz_tight`** (`4k` tight mult-32, frozen BN, `FullZ`, `z3d`, `scatter_aug`, `mse_w=0.5`) | `val (78)` | `61.405±11.00` | `30.046` | `0.9592` | **`47.31`** | `110.99 (-47.3)` | `42.85 (-5.0)` | `69.24 (+52.1)` | `140.39 (+29.9)` | `41.68 (+18.2)` | `82.56` | `33.42` | `5.86` | `0.8079` | `5.069` | **`8.0 s`** |

- **Key Diagnostic (`exp10_1b` vs `v9_sa_axial` `61.196 / 0.8093 / 4.896`)**:
  - **Massive speed & tight-FOV win**: **`8.0 s/case`** (**8.3× faster** than 6-view `v9` `66.2 s`!), `2ABA041` `48.486 (pad-512) → 46.432 (tight 320×320)`, `2ABB092` `79.668 (384) → 79.399 (tight 448×480)`.
  - **`HN` improved**: `68.15 → 67.88 HU (-0.27 HU)`, `mDice 0.8636` tied, `HD95 3.03 mm` tied, `Zgrad 47.35 → 47.31 HU`. Best wins: `2THB011 -4.2 HU`, `2ABE158 -1.5 HU`, `2THA039 -1.4 HU`, `2HNA077 -1.2 HU`.
  - **Root cause of `+0.209 HU` MAE regression**: uniform **`+1.2 ~ +3.1 HU` positive global bias shift across ALL tissues** (`Air +2.6`, `Lung +3.1`, `Fat +1.8`, `Soft +2.0`, `Bone +1.2`) caused by `mse_w=0.5` + `scatter_aug` additive haze (whereas `Bone` pulled hard on positive shift and `Lung/Air` suffered!).
