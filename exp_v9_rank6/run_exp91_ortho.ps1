$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\exp_v9_rank6\logs\exp91_ortho.log"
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

Run-Step "train_exp91_coronal" $py "exp_v9_rank6/train_hr_25d_ortho_v9.py --exp_name exp91_coronal_anatft --plane coronal --arch seresnext --init_ckpt ARCHIVE_v8_Rank8_25D_No2/weights/hr_25d_coronal.pt --freeze_enc_bn 1 --oar_bnd_w 0.15 --oar_mean_w 0.20 --lr 1.0e-4 --encoder_lr 1.0e-5 --num_steps 6000 --eval_every 2000 --eval_test 0 --out_dir exp_v9_rank6/checkpoints/exp91_coronal_anatft"

Run-Step "train_exp91_sagittal" $py "exp_v9_rank6/train_hr_25d_ortho_v9.py --exp_name exp91_sagittal_anatft --plane sagittal --arch seresnext --init_ckpt ARCHIVE_v8_Rank8_25D_No2/weights/hr_25d_sagittal.pt --freeze_enc_bn 1 --oar_bnd_w 0.15 --oar_mean_w 0.20 --lr 1.0e-4 --encoder_lr 1.0e-5 --num_steps 6000 --eval_every 2000 --eval_test 0 --out_dir exp_v9_rank6/checkpoints/exp91_sagittal_anatft"

"=== EXP 9.1 ORTHO COMPLETED ===" | Tee-Object -FilePath $log -Append
