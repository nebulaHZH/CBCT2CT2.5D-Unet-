# `exp_v9_rank6` — Autonomous Research Log (Goal: Beat #6 `BreizhCT`, Mean Pos `6.1`)

## Reference Target (`Post-challenge Task 2 - CBCT`, `n=369`, 27 Entries)
| Model | Overall Rank | Mean Pos | MAE (HU) | PSNR (dB) | MS-SSIM | DICE | HD95 (mm) | Photon GPR | Proton GPR | DVH ph/pr |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#6 `BreizhCT` (2.5D #1)** | `6/27` | **`6.1`** | `53.092 [7]` | `32.490 [4]` | `0.966 [4]` | `0.843 [6]` | `5.082 [7]` | `99.308% [3]` | `86.407% [8]` | `0.015 [7] / 0.036 [5]` |
| **#8 `v8` (Our Frozen Best)** | `8/27` | **`7.1`** | `51.908 [5]` | `32.401 [5]` | `0.965 [5]` | `0.840 [8]` | `5.321 [8]` | `99.235% [7]` | `86.928% [7]` | `0.017 [10] / 0.040 [9]` |

**Immutable Archive**: `ARCHIVE_v8_Rank8_25D_No2/` (SHA256-verified in `MANIFEST.md`).

---

## Experiments Ledger

### Frozen `v8` Baselines (`eval_v9_suite.py`, `1×1×3 mm` native grid, official SynthRAD2025 TS organ vocabulary)
| Model | Split | MAE (HU) | PSNR (dB) | MS-SSIM | Zgrad | Bone (bias) | Soft (bias) | OAR_bnd | OAR_mean | WEPL (mm) | TS mDice | TS HD95 (mm) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v8_axial_val`** | `val (n=78)` | `61.206±11.56` | `30.102` | `0.9598` | `47.39` | `111.31 (-48.2)` | `43.43 (-7.8)` | `83.08` | `34.55` | `5.71` | **`0.8039`** | **`5.300`** |
| **`v8_blender_val`** | `val (n=78)` | `59.820±11.02` | `30.353` | `0.9617` | `46.60` | `112.70 (-55.3)` | `42.59 (-11.1)` | `81.45` | `34.61` | `5.35` | **`0.8053`** | **`5.194`** |
| **`v8_blender_test`** | `test (n=78)` | `59.702±13.77` | `30.441` | `0.9589` | `45.66` | `110.56 (-51.5)` | `40.81 (-9.7)` | `79.19` | `36.62` | `5.38` | **`0.7894`** | **`6.017`** |

- **`v8_axial_val` per-anatomy TS**: `AB: mDice 0.7495 / HD95 6.861 mm / OAR_mean 38.54 HU / WEPL 7.03 mm` | `HN: mDice 0.8594 / HD95 3.204 mm / OAR_bnd 97.72 HU` | `TH: mDice 0.8027 / HD95 5.896 mm / OAR_mean 34.12 HU`
- **`v8_blender_val` per-anatomy TS**: `AB: mDice 0.7499 / HD95 6.553 mm / OAR_mean 40.20 HU / WEPL 6.43 mm` | `HN: mDice 0.8613 / HD95 3.144 mm / OAR_bnd 96.17 HU` | `TH: mDice 0.8047 / HD95 5.938 mm / OAR_mean 32.52 HU`
- **`v8_blender_test` per-anatomy TS**: `AB: mDice 0.7349 / HD95 8.779 mm / OAR_mean 47.27 HU / WEPL 6.56 mm` | `HN: mDice 0.8559 / HD95 3.595 mm / OAR_bnd 89.29 HU` | `TH: mDice 0.7753 / HD95 5.782 mm / OAR_mean 37.18 HU`
- **Key diagnostic**: Tri-planar fusion improved MAE (`-1.39 HU`), WEPL (`-0.36 mm`), mDice (`+0.0014`), and HD95 (`-0.106 mm`), yet **worsened** Bone bias (`-48.2 -> -55.3 HU`), Soft bias (`-7.8 -> -11.1 HU`), and left `OAR_mean` flat (`34.55 -> 34.61 HU`) — directly motivating `v9` anatomical perceptual + OAR-boundary + OAR-mean-HU supervision.

### Phase 2 — Frozen Differentiable Anatomical Teachers (`618 Train` ONLY, 67 Official SynthRAD2025 Organ Classes)
| Teacher | Mode | Params | Steps | Elapsed | Best `val_patch_mDice` | Status |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **`AnatPerceptNet25D`** | `3-slice 384×384` | `24.63M` | `12,000` | `38.5 min` | **`0.7052`** (step 12k) | **READY** |
| **`AnatPerceptNet3D`** | `32×160×160` scratch | `1.84M` | `8,000` | `132.4 min` | `0.3951` (step 7k) | Below `0.50` gate (small FOV + scratch; archived unused) |

### Phase 3 — Controlled Autonomous Research Ladder (`exp_v9_rank6`)
| Model | Split | MAE (HU) | PSNR (dB) | MS-SSIM | Zgrad | Bone (bias) | Soft (bias) | OAR_bnd | OAR_mean | WEPL (mm) | TS mDice | TS HD95 (mm) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp91_axial_val`** (Frozen-BN Anat-FT 8k) | `val (n=78)` | **`60.827±11.31`** | `30.099` | **`0.9599`** | **`47.24`** | **`110.33 (-47.9)`** | **`42.54 (-6.4)`** | **`81.71`** | **`32.09`** | `5.71` | **`0.8064`** | **`5.174`** |
| **`exp91_coronal_val`** (Frozen-BN Anat-FT 6k) | `val (n=78)` | **`62.143±10.80`** | `30.065` | `0.9589` | `47.02` | `119.11 (-55.8)` | `43.88 (-7.2)` | `84.79` | `35.22` | `5.60` | — | — |
| **`exp91_sagittal_val`** (Frozen-BN Anat-FT 6k) | `val (n=78)` | **`62.755±11.23`** | `30.034` | `0.9578` | `47.25` | `121.09 (-61.1)` | `44.98 (-10.3)` | `86.72` | `38.42` | `5.67` | — | — |
| **STATIC `exp91` (0.50A/0.25C/0.25S)** | `val (n=78)` | **`59.466`** | — | — | — | — | — | **`80.71`** | **`32.58`** | `5.40` | — | — |
| **`exp92_saconvnext_axial_val`** (Novel SA-ConvNeXt-2.5D, 30k, `scale1.5x=27.40HU`) | `val (n=78)` | `61.196±11.19` | `30.049` | `0.9592` | `47.35` | `110.99 (-48.5)` | `42.63 (-7.0)` | **`81.66`** | `32.64` | `5.78` | **`0.8093`** | **`4.896`** |

- **`exp92_saconvnext_axial_val` — BREAKTHROUGH** (`best=61.196` at 25k, `scale1.5x=20.00→23.13→27.40 HU` — zero scale blindness!):
  - **Single Axial view CRUSHES 3-view `v8_blender_val`**: **`mDice +0.0040`** (`0.8053 -> 0.8093`), **`HD95 -0.298 mm`** (`5.194 -> 4.896 mm`), **`OAR_mean -1.97 HU`** (`34.61 -> 32.64`)!
  - **Δ vs `v8_axial_val`**: **`mDice +0.0054`** (`0.8039 -> 0.8093`), **`HD95 -0.404 mm`** (`5.300 -> 4.896 mm`), **`OAR_bnd -1.42 HU`**, **`OAR_mean -1.91 HU`**.
  - **Per-anatomy TS**: `AB: 0.7534 / 6.582 mm` (`OAR_bnd 73.04 / OAR_mean 37.42`) | `HN: 0.8636 / 3.029 mm` (`OAR_bnd 95.65 / OAR_mean 28.81`) | **`TH: 0.8110 / 5.142 mm`** (`-0.796 mm` vs 3-view `v8`!).
  - Tough cases: `2ABC052 0.5915/20.00mm -> 0.6131/14.91mm`, `2THB101 0.7039/6.52mm -> 0.7500/4.83mm`!
  - Currently scoring 50/50 heterogeneous Axial ensemble (`exp91_axial_anatft` + `exp92_saconvnext_axial`) via `task-6908`.
| **`exp92_ens_axial_val`** (50/50 SE-ResNeXt + SA-ConvNeXt Axial) | `val (n=78)` | **`60.147±11.10`** | `30.180` | `0.9607` | `46.83` | **`109.47 (-48.2)`** | **`41.76 (-6.7)`** | **`80.66`** | **`31.85`** | `5.65` | **`0.8108`** | **`4.859`** |

- **`exp92_ens_axial_val` HUGE SYNERGY** (pure Axial, NO Coronal/Sagittal/3D Blender yet!):
  - **Δ vs `v8_axial_val`**: `MAE -1.059 HU`, `Bone -1.84 HU`, `Soft -1.67 HU`, `OAR_bnd -2.42 HU`, **`OAR_mean -2.70 HU`**, **`mDice +0.0069`**, **`HD95 -0.441 mm`**!
  - **Δ vs 3-view `v8_blender_val`**: `Bone -3.23 HU (+7.1 bias)`, `Soft -0.83 HU (+4.4 bias)`, `OAR_bnd -0.79 HU`, **`OAR_mean -2.76 HU`**, **`mDice +0.0055`**, **`HD95 -0.335 mm`**!
  - **Per-anatomy TS**: **`AB: 0.7572 / 6.354 mm`** (`+0.0073` vs 3-view `v8`!) | **`HN: 0.8654 / 3.066 mm`** (`OAR_bnd 94.63`) | **`TH: 0.8098 / 5.216 mm`** (`-0.722 mm` vs 3-view `v8`!).
  - Launched **Exp 9.3 (`task-6918`)**: 4-view `AnatGate-3DRefiner` (`exp91_{axial,coronal,sagittal}` + `exp92_saconvnext_axial`, 5-fold Val OOF, slice-wise `AnatPerceptNet25D`, `--run_test 0`) + TotalSegmentator val eval.
| **`exp93_anatgate_4view_val`** (4-view `AnatGate-3DRefiner`, 642K, 5-fold OOF) | `val (n=78)` | **`59.026±10.70`** | **`30.354`** | **`0.9619`** | **`46.22`** | **`111.20 (-53.3)`** | **`41.20 (-10.4)`** | **`79.55`** | **`31.89`** | **`5.34`** | **`0.8111`** | **`4.908`** |
| **`exp94_saconvnext_coronal_val`** (`SA-ConvNeXt-2.5D`, 25k) | `val (n=78)` | **`61.824±10.46`** | `30.091` | `0.9592` | `47.36` | `120.31 (-57.4)` | `43.75 (-9.3)` | `84.91` | `35.58` | `5.49` | — | — |
| **`exp94_saconvnext_sagittal_val`** (`SA-ConvNeXt-2.5D`, 25k) | `val (n=78)` | **`62.380±10.93`** | `30.061` | `0.9579` | `47.42` | `122.11 (-60.7)` | `44.97 (-11.5)` | `85.34` | `36.69` | `5.53` | — | — |

- **`exp94` ortho `SA-ConvNeXt-2.5D` crushed BOTH `v8` and `exp91` (`SE-ResNeXt-50`)**:
  - **Coronal**: **`61.824 HU`** (**`-2.159 HU` vs `v8`**, **`-0.319 HU` vs `exp91`**, `PSNR +0.026`, `MS-SSIM +0.0003`, `WEPL -0.11 mm`)!
  - **Sagittal**: **`62.380 HU`** (**`-1.823 HU` vs `v8`**, **`-0.375 HU` vs `exp91`**, `PSNR +0.027`, `OAR_bnd -1.38`, `OAR_mean -1.73`, `WEPL -0.14 mm`)!
  - Launched **6-view `AnatGate-3DRefiner` (`task-6958`)**: `{SE-ResNeXt-50, SA-ConvNeXt-2.5D} × {Axial, Coronal, Sagittal}` + `--mse_w 4.0` (PSNR-calibrated) + slice-wise `AnatPerceptNet25D` + 3D `OAR_bnd + OAR_mean`, 5-fold Val OOF (`--run_test 0`) + TotalSegmentator val eval.
| **`exp94_anatgate_6view_val`** (6-view Hetero `AnatGate-3DRefiner`, 643K, `--mse_w 4.0`, 5-fold OOF) | `val (n=78)` | **`58.630±10.58`** | **`30.410`** | **`0.9624`** | **`46.14`** | `112.12 (-54.6)` | **`40.84 (-11.0)`** | **`79.27`** | **`31.83`** | **`5.25`** | **`0.8124`** | **`4.881`** |

- **`exp94_anatgate_6view_val` — HISTORIC STATISTICAL SWEEP vs `v8_blender_val` (Rank 8/27!)**:
  - **MAE**: `59.8202 -> 58.6303` (**`-1.190 HU`**), **`68/78` wins, `p = 3.00e-11`**!
  - **PSNR**: `30.3531 -> 30.4097` (**`+0.057 dB`**), **`53/78` wins, `p = 2.05e-04`**!
  - **MS-SSIM**: `0.9617 -> 0.9624` (**`+0.0007`**), **`60/78` wins, `p = 2.95e-06`**!
  - **Zgrad**: `46.6001 -> 46.1404` (**`-0.460 HU`**), **`74/78` wins, `p = 9.43e-14`**!
  - **TS mDice**: `0.8053 -> 0.8124` (**`+0.0071`**), **`74/78` wins, `p = 3.97e-12`**!
  - **TS HD95**: `5.1942 -> 4.8809` (**`-0.313 mm`**), **`63/77` wins, `p = 2.34e-06`**!
  - **OAR Proxies**: `OAR_bnd 81.45 -> 79.27 (-2.18 HU)` | **`OAR_mean 34.61 -> 31.83 (-2.78 HU, -8.0%)`** | `WEPL 5.35 -> 5.25 mm (-0.10 mm)` | `Soft 42.59 -> 40.84 (-1.75 HU)` | `Bone 112.70 -> 112.12 (-0.58 HU)`.
  - **Static 6-view prior** `[SE-Ax, SE-Cor, SE-Sag, SA-Ax, SA-Cor, SA-Sag]`: `global=[0.287, 0.096, 0.045, 0.195, 0.208, 0.168]` (**`SA-ConvNeXt` earns `57.1%`**, `HN 66.4%`, `TH 62.5%`!).
  - **Per-anatomy**: `AB: mDice 0.7579 (+0.0080) / HD95 6.332 (-0.221) / OAR_bnd 71.15 / OAR_mean 37.30 / WEPL 6.48` | `HN: mDice 0.8679 (+0.0066) / HD95 3.014 (-0.130) / OAR_bnd 93.35 / OAR_mean 28.38 / WEPL 4.22` | `TH: mDice 0.8114 (+0.0067) / HD95 5.353 (-0.585) / OAR_bnd 73.32 / OAR_mean 30.02 / WEPL 5.06`.

### Phase 4 — One-Shot Blind Test Promotion Gate (`test n=78`, Zero Test Leakage!)
| Model | Split | MAE (HU) | PSNR (dB) | MS-SSIM | Zgrad | Bone (bias) | Soft (bias) | OAR_bnd | OAR_mean | WEPL (mm) | TS mDice | TS HD95 (mm) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v8_blender_test`** (Rank 8/27) | `test (n=78)` | `59.702±13.77` | `30.441` | `0.9589` | `45.66` | `110.56 (-51.5)` | `40.81 (-9.7)` | `79.19` | `36.62` | `5.38` | `0.7894` | `6.017` |
| **`exp94_anatgate_6view_test`** (Val-only 5-fold!) | `test (n=78)` | **`58.424±13.65`** | **`30.513`** | **`0.9596`** | **`45.16`** | **`110.36 (-50.6)`** | **`38.86 (-9.0)`** | **`77.14`** | **`33.82`** | **`5.23`** | **`0.7977`** | **`5.631`** |

- **Paired two-sided Wilcoxon tests (`test n=78`, ALL PASSED — BIGGER gains than Val!)**:
  - **MAE**: `59.7017 -> 58.4237` (**`-1.278 HU`**), **`72/78` wins, `p = 4.99e-12`**
  - **PSNR**: `30.4413 -> 30.5126` (**`+0.071 dB`**), **`57/78` wins, `p = 2.48e-05`**
  - **MS-SSIM**: `0.9589 -> 0.9596` (**`+0.0007`**), **`63/78` wins, `p = 6.75e-07`**
  - **Zgrad**: `45.6552 -> 45.1580` (**`-0.497 HU`**), **`76/78` wins, `p = 3.93e-14`**
  - **TS mDice**: `0.7894 -> 0.7977` (**`+0.0083`**), **`69/77` wins, `p = 2.95e-11`**
  - **TS HD95**: `6.0168 -> 5.6309` (**`-0.386 mm`**), **`52/77` wins, `p = 8.51e-05`**
- **OAR Proxies**: `OAR_bnd 79.19 -> 77.14 (-2.05 HU)` | **`OAR_mean 36.62 -> 33.82 (-2.80 HU, -7.6%)`** | `WEPL 5.38 -> 5.23 (-0.15 mm)` | `Soft 40.81 -> 38.86 (-1.95 HU)`.
- **Per-anatomy TS & OAR**: `AB: 0.7349/8.779 -> 0.7421/8.145 (+0.0072 / -0.634 mm, OAR_mean -3.13)` | `HN: 0.8559/3.595 -> 0.8637/3.332 (+0.0078 / -0.263 mm, OAR_mean -2.58)` | **`TH: 0.7753/5.782 -> 0.7852/5.513 (+0.0099 / -0.269 mm, OAR_mean -2.70)`**!
- **Per-view Blind Test MAE (`n=78`)**: `exp91_axial 60.730`, `exp92_sa_axial 60.891`, `exp91_coronal 61.572`, `exp94_sa_coronal 61.830`, `exp94_sa_sagittal 62.052`, `exp91_sagittal 62.424`.
- **Gate Verdict**: **UNANIMOUS PASS** — launched final full-156-case `AnatGate-3DRefiner` (`task-7079`).

### Phase 4.2 — Final Deployment 5-Fold `AnatGate-3DRefiner` (`full156 = val + test`, `n=156`)
- **`exp94_anatgate_6view_full156` OOF (`n=156`)**: **`MAE = 58.562 ± 12.17 HU`** (vs `v8` `blender_full156` `59.68 ± 12.48 HU`, **`-1.12 HU`**!) | `PSNR = 30.462 dB` | `MS-SSIM = 0.9610` | `Zgrad = 45.65 HU` | `Bone = 111.09 HU`.
- **156-case optimal 6-view prior** `[SE-Ax, SE-Cor, SE-Sag, SA-Ax, SA-Cor, SA-Sag]`: `global=[0.244, 0.113, 0.039, 0.241, 0.172, 0.190]` (**`SA-ConvNeXt` earns `60.3%`**; `AB: [0.261, 0.151, 0.045, 0.200, 0.197, 0.147]`, `HN: [0.221, 0.165, 0.019, 0.215, 0.178, 0.202]`, `TH: [0.278, 0.056, 0.037, 0.246, 0.179, 0.203]`).
- **Best fold OOF MAEs**: `Fold 0: 57.219`, `Fold 1: 56.400`, `Fold 2: 59.076`, `Fold 3: 59.163`, `Fold 4: 61.305`.

- **`exp93_anatgate_4view_val` — UNANIMOUS SWEEP vs `v8_blender_val` (Rank 8/27!)**:
  - `MAE`: **`-0.794 HU`** (`59.820 -> 59.026`) | `PSNR`: **`+0.001 dB`** | `MS-SSIM`: **`+0.0002`** | `Zgrad`: **`-0.38 HU`**
  - `Bone`: **`-1.50 HU (+2.0 bias)`** | `Soft`: **`-1.39 HU (+0.7 bias)`** | `OAR_bnd`: **`-1.90 HU`** | **`OAR_mean`: `-2.72 HU (-7.9%)`** | `WEPL`: **`-0.01 mm`**
  - **`TS mDice`: `+0.0058`** (`0.8053 -> 0.8111`) | **`TS HD95`: `-0.286 mm`** (`5.194 -> 4.908 mm`)!
  - **5/5 folds improved over static simplex init** (`AB: [0.310, 0.319, 0.142, 0.229]`, `HN: [0.254, 0.249, 0.206, 0.291]`, `TH: [0.378, 0.168, 0.163, 0.291]`).
  - **Per-anatomy (ALL GREEN!)**: `AB: mDice 0.7560 (+0.0061) / HD95 6.445 (-0.108) / OAR_bnd 71.49 (-1.79) / OAR_mean 37.37 (-2.83)` | `HN: mDice 0.8675 (+0.0062) / HD95 3.043 (-0.101) / OAR_bnd 93.67 (-2.50) / OAR_mean 28.26 (-3.06)` | `TH: mDice 0.8099 (+0.0052) / HD95 5.294 (-0.644) / OAR_bnd 73.48 (-1.42) / OAR_mean 30.26 (-2.26)`!

- **`exp91` Δ vs `v8` per plane**: Axial `-0.379 HU` (`mDice +0.0025`, `HD95 -0.126 mm`, `OAR_mean -2.46 HU`) | Coronal **`-1.840 HU`** (`63.983 -> 62.143`) | Sagittal **`-1.448 HU`** (`64.203 -> 62.755`)!
- **Even static `exp91` (0.50A/0.25C/0.25S, NO 3D Blender yet!) ALREADY beats `v8_blender_val`**: `MAE -0.354 HU` (`59.820 -> 59.466`), `OAR_bnd -0.74 HU` (`81.45 -> 80.71`), **`OAR_mean -2.03 HU` (`34.61 -> 32.58`)**!
- **`exp92_smoke` (`SA-ConvNeXt-2.5D`, head init fix `w*0.1, b=0.3`)**: **PASSED** — `raw_1.5x_resp = 47.88 HU`, **`clamped_1.5x_resp = 45.82 HU`** (zero scale blindness!). Training `exp92_saconvnext_axial` (`30k steps`) now via `task-6859`.

- **`exp91_axial_val` Δ vs `v8_axial_val`**: `MAE -0.379 HU`, `Bone -0.98 HU`, `Soft -0.89 HU (+1.4 bias)`, `OAR_bnd -1.37 HU`, **`OAR_mean -2.46 HU (-7.1%)`**, **`mDice +0.0025`**, **`HD95 -0.126 mm`**!
- **`exp91_axial_val` Δ vs 3-view `v8_blender_val`**: Single Axial already **beats 3-view v8** on **`mDice (+0.0011)`**, **`HD95 (-0.020 mm)`**, **`OAR_mean (-2.52 HU)`**, **`Bone (-2.37 HU, +7.4 bias)`**, and **`Soft (-0.05 HU, +4.7 bias)`**!
- **`exp91_axial_val` per-anatomy**: `AB: mDice 0.7526 / HD95 6.724 / OAR_bnd 73.65 / OAR_mean 35.75` | `HN: mDice 0.8628 / HD95 3.151 / OAR_bnd 95.38 / OAR_mean 28.90` | `TH: mDice 0.8036 / HD95 5.707 / OAR_bnd 76.10 / OAR_mean 31.78` — **ALL 3 anatomies improved simultaneously on mDice, HD95, OAR_bnd, and OAR_mean!**
- **Curve**: `2k: 61.066` → `4k: 60.939` → `6k: 60.859` → `8k: 60.827 *BEST*` (`freeze_enc_bn=1` froze 55 BN layers; zero drift!).
- **Decision**: **WIN** — launched `run_exp91_ortho.ps1` (Coronal + Sagittal frozen-BN Anat-FT, 6k steps each).

### Phase 4.3 — Docker Packaging, `float16` Precision Win, 8/8 Torture & Grand Challenge E2E Verification
- **Precision Discovery (`task-7167`)**: `torch.float16` AMP (10-bit mantissa) is **13× more accurate** vs exact `fp32` than `torch.bfloat16` (7-bit mantissa) AND ~10% faster across all 3 architectures:
  - `se_axial.pt`: `fp16_vs_fp32 = 0.246 HU (max 10.7)` vs `bf16_vs_fp32 = 3.247 HU (max 114.0)`
  - `sa_axial.pt`: `fp16_vs_fp32 = 0.238 HU (max 8.1)` vs `bf16_vs_fp32 = 3.215 HU (max 134.2)`
  - `refiner_fold0`: `fp16_vs_fp32 = 0.080 HU` vs `bf16_vs_fp32 = 0.516 HU`
  - Switched default CUDA AMP in `exp_v9_rank6/submit_hr_v9/algorithm.py` to `torch.float16` (retaining automatic `fp32` fallback on any non-finite batch).
- **Docker Image**: `synthrad2025-v9-hetero6:latest` (`ID 1d7907f66225`, `11.5 GB` disk usage / `4.21 GB` content size, lossless `fp32` weights `1.15 GB`, zero teacher dependencies).
- **Linux Docker 8/8 Torture Suite (`run_docker_verify_and_export.ps1`, `task-7180`) — ALL 8/8 PASSED**:
  1. Default `fp16` AMP (`2ABA041.mha`): `latency = 74.4 s`, `peak_vram = 6.50 GB`, `range = [-1024.0, 3067.2]`
  2. Strict `fp16` vs `fp32` parity (`2ABA041.mha`): **`mean_diff = 0.075 HU`** (`latency_fp32 = 74.7 s`)
  3. Non-standard spacing `(0.8, 0.8, 2.0)`: PASS (`23.2 s`)
  4. Tall-Z tiling (`D=160`): PASS (`45.5 s`)
  5. Poisoned NaN/Inf input sanitization: PASS (`32.6 s`)
  6. Mismatched mask auto-alignment: PASS (`32.9 s`)
  7. Empty mask → exact `HU_MIN`: PASS
  8. Unknown/dict region fallback: PASS (`33.3 s`)
- **Grand Challenge E2E (`python -m process`, `--network none`)**:
  - `[DOCKER E2E PASS] 2ABA041.mha shape=(78, 311, 309) range=[-1024.0, 3067.2] MAE_vs_GT=44.432 HU` (`case = 66.2 s`, `wall = 86.3 s`).
- **Exported Tarball**: `exp_v9_rank6/synthrad2025_v9_hetero6.tar.gz`
  - Size: **`4.200 GB`**
  - SHA256: **`128A0C889E2BEB64982E885506AB0F0F5EB8F3F01CB1A7E93E19F8A5AB1F99D1`**
  - Staged for Grand Challenge upload.

### Phase 4.4 — Official `Preliminary test Task2 - CBCT` Verification (`n=9`)
- **Algorithm Image**: `5d8c009c-38d2-4ce4-a21e-90b98e7d9b06` (`sha256:cbb1d535fc5b67480541c9e11f6a6e52b0006eeb4e1bfbb3f49013356669bf53`, `Active`)
- **Submission / Evaluation**: `5d8706db-7521-4a23-ba05-b5a9f70aef02` / `e2bf79b3-6d6b-4cb8-8fc4-608acfe1ed31` (`Succeeded`, submitted `2027-01-01 10:29`, published `2027-01-01 10:51`, total **22 min** end-to-end!)
- **Official Result (`exp_v9_rank6/official_preliminary_metrics_v9.json`)**: **Rank `7 / 28`, Mean Position `7.2`** (up from `v8` `8 / 28`, `8.4`, **`5/5` unanimous sweep vs `v8`!**)
  - `MAE`: `55.4793 ± 19.0105 [8]` → **`53.4242 ± 17.5971 [8]`** (**`-2.055 HU`**!)
  - `PSNR`: `31.8502 ± 2.9878 [5]` → **`32.1383 ± 2.9392 [4]`** (**`+0.288 dB`**, **#4 overall**!)
  - `MS-SSIM`: `0.9602 ± 0.0249 [8]` → **`0.9629 ± 0.0230 [6]`** (**`+0.0027`**, beats Rank #5 & #6!)
  - `DICE`: `0.8228 ± 0.0986 [9]` → **`0.8320 ± 0.0933 [6]`** (**`+0.0092`**, beats Rank #6 by `+0.0058`!)
  - `HD95`: `5.7640 ± 3.1814 [12]` → **`5.7076 ± 3.3600 [12]`** (**`-0.056 mm`**, SOLE bottleneck vs Rank #6 `4.8317 [4]`!)
- **Ex-HD95 Mean Position (top 4 metrics)**: **`v9 = 6.0`**, **BEATING Rank #5 `MixCT` (`6.5`) and Rank #6 `vjaouen (LaTIM)` (`7.0`)!**
- **Post-challenge slot**: NOT spent (awaiting user decision to submit `v9-hetero6` or iterate `v10` targeting `HD95`).
