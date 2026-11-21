@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
echo ============================================================
echo  CBCT2CT-UNet  training (256x256, 5-slice input -> centre slice)
echo  Produced the reported results: body PSNR 30.08 dB / MAE 74.6 HU
echo  Runtime: ~7-8 h on Quadro P4000 8GB
echo ============================================================
"%PY%" -u train_unet.py ^
  --cache_dir data/real_cache256 --spatial_size 256 ^
  --anatomy BRAIN PELVIS --in_channels 5 ^
  --batch_size 4 --num_workers 4 --val_ratio 0.2 --seed 42 ^
  --num_steps 15000 --lr 2e-4 --weight_decay 1e-4 --warmup_steps 500 ^
  --eval_every 1500 --log_every 500 --soft_tissue_weight 2.0 ^
  --base_ch 48 --num_res_units 2 ^
  --checkpoint_dir checkpoints --exp_name unet256
echo.
echo Done. Closing in 10s...
timeout /t 10
