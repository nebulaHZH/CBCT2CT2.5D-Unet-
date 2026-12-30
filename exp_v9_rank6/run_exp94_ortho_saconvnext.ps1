$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\exp_v9_rank6\logs\exp94_ortho_saconvnext.log"
New-Item -ItemType Directory -Force -Path "$root\exp_v9_rank6\logs" | Out-Null

function Run-Step-Retry($label, $exe, $argsList, $maxTries = 4) {
    for ($try = 1; $try -le $maxTries; $try++) {
        $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        "=== [$ts] START $label (try $try/$maxTries) ===" | Tee-Object -FilePath $log -Append
        cmd /c "`"$exe`" $argsList 2>&1" | Tee-Object -FilePath $log -Append
        $ec = $LASTEXITCODE
        $ts2 = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        "=== [$ts2] END $label (try $try, exit=$ec) ===" | Tee-Object -FilePath $log -Append
        if ($ec -eq 0) { return }
        Start-Sleep -Seconds 5
    }
    Write-Error "$label failed after $maxTries retries"
    exit 1
}

if (-not (Test-Path "$root\exp_v9_rank6\checkpoints\exp94_saconvnext_coronal\val_eval.json")) {
    Run-Step-Retry "train_exp94_saconvnext_coronal" $py "exp_v9_rank6/train_hr_25d_ortho_v9.py --exp_name exp94_saconvnext_coronal --plane coronal --arch sa_convnext --batch_size 3 --grad_accum 4 --num_workers 2 --oar_bnd_w 0.15 --oar_mean_w 0.20 --lr 2.5e-4 --encoder_lr 8e-5 --num_steps 25000 --eval_every 5000 --eval_slice_stride 2 --resume 1 --eval_test 0 --out_dir exp_v9_rank6/checkpoints/exp94_saconvnext_coronal" 4
} else {
    "=== SKIP train_exp94_saconvnext_coronal (already done) ===" | Tee-Object -FilePath $log -Append
}

if (-not (Test-Path "$root\exp_v9_rank6\checkpoints\exp94_saconvnext_sagittal\val_eval.json")) {
    Run-Step-Retry "train_exp94_saconvnext_sagittal" $py "exp_v9_rank6/train_hr_25d_ortho_v9.py --exp_name exp94_saconvnext_sagittal --plane sagittal --arch sa_convnext --batch_size 3 --grad_accum 4 --num_workers 2 --oar_bnd_w 0.15 --oar_mean_w 0.20 --lr 2.5e-4 --encoder_lr 8e-5 --num_steps 25000 --eval_every 5000 --eval_slice_stride 2 --resume 1 --eval_test 0 --out_dir exp_v9_rank6/checkpoints/exp94_saconvnext_sagittal" 4
} else {
    "=== SKIP train_exp94_saconvnext_sagittal (already done) ===" | Tee-Object -FilePath $log -Append
}

"=== EXP 9.4 ORTHO SA-CONVNEXT COMPLETED ===" | Tee-Object -FilePath $log -Append
