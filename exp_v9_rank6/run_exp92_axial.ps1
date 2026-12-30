$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\exp_v9_rank6\logs\exp92_axial.log"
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

if (-not (Test-Path "$root\exp_v9_rank6\checkpoints\exp92_saconvnext_axial\val_eval.json")) {
    Run-Step-Retry "train_exp92_axial" $py "exp_v9_rank6/train_hr_25d_v9.py --exp_name exp92_saconvnext_axial --arch sa_convnext --teacher25d_ckpt exp_v9_rank6/checkpoints/teacher_25d/best.pt --anat_feat_w 0.015 --anat_logit_w 0.0035 --oar_bnd_w 0.15 --oar_mean_w 0.20 --lr 2.5e-4 --encoder_lr 8e-5 --num_workers 2 --num_steps 30000 --eval_every 5000 --eval_test 0 --resume 1 --out_dir exp_v9_rank6/checkpoints/exp92_saconvnext_axial" 4
} else {
    "=== SKIP train_exp92_axial (val_eval.json already exists) ===" | Tee-Object -FilePath $log -Append
}

Run-Step-Retry "eval_exp92_axial_val" $py "exp_v9_rank6/eval_v9_suite.py --name exp92_saconvnext_axial_val --pred_dir exp_v9_rank6/checkpoints/exp92_saconvnext_axial/val_preds --subset val --run_ts 1 --ts_cache_dir exp_v9_rank6/ts_eval_cache/exp92_saconvnext_axial_val --out_json exp_v9_rank6/eval_exp92_saconvnext_axial_val.json" 4

"=== EXP 9.2 AXIAL COMPLETED ===" | Tee-Object -FilePath $log -Append
