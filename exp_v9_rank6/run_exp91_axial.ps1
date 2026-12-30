$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\exp_v9_rank6\logs\exp91_axial.log"
New-Item -ItemType Directory -Force -Path "$root\exp_v9_rank6\logs" | Out-Null

function Run-Step($label, $exe, $argsList) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    "=== [$ts] START $label ===" | Tee-Object -FilePath $log -Append
    cmd /c "`"$exe`" $argsList 2>&1" | Tee-Object -FilePath $log -Append
    $ec = $LASTEXITCODE
    $ts2 = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    "=== [$ts2] END $label (exit=$ec) ===" | Tee-Object -FilePath $log -Append
    if ($ec -ne 0) {
        Write-Error "$label failed with exit code $ec"
        exit $ec
    }
}

Run-Step "train_exp91_axial" $py "exp_v9_rank6/train_hr_25d_v9.py --exp_name exp91_axial_anatft --arch seresnext --init_ckpt ARCHIVE_v8_Rank8_25D_No2/weights/hr_25d_axial.pt --freeze_enc_bn 1 --teacher25d_ckpt exp_v9_rank6/checkpoints/teacher_25d/best.pt --anat_feat_w 0.015 --anat_logit_w 0.0035 --oar_bnd_w 0.15 --oar_mean_w 0.20 --lr 1.0e-4 --encoder_lr 1.0e-5 --num_steps 8000 --eval_every 2000 --eval_test 0 --out_dir exp_v9_rank6/checkpoints/exp91_axial_anatft"

Run-Step "eval_exp91_axial_val" $py "exp_v9_rank6/eval_v9_suite.py --name exp91_axial_val --pred_dir exp_v9_rank6/checkpoints/exp91_axial_anatft/val_preds --subset val --run_ts 1 --ts_cache_dir exp_v9_rank6/ts_eval_cache/exp91_axial_val --out_json exp_v9_rank6/eval_exp91_axial_val.json"

"=== EXP 9.1 AXIAL COMPLETED ===" | Tee-Object -FilePath $log -Append
