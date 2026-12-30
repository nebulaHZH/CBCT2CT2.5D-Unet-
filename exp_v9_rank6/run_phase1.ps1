$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$py_ts = "$root\.venv_ts\Scripts\python.exe"
$log = "$root\exp_v9_rank6\logs\phase1_run.log"
New-Item -ItemType Directory -Force -Path "$root\exp_v9_rank6\logs" | Out-Null

function Run-Step-Retry($label, $exe, $argsList, $maxTries = 6) {
    for ($try = 1; $try -le $maxTries; $try++) {
        $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        "=== [$ts] START $label (try $try/$maxTries) ===" | Tee-Object -FilePath $log -Append
        cmd /c "`"$exe`" $argsList 2>&1" | Tee-Object -FilePath $log -Append
        $ec = $LASTEXITCODE
        $ts2 = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        "=== [$ts2] END $label (try $try, exit=$ec) ===" | Tee-Object -FilePath $log -Append
        if ($ec -eq 0) { return }
        Start-Sleep -Seconds 3
    }
    Write-Error "$label failed after $maxTries retries"
    exit 1
}

if (-not (Test-Path "$root\exp_v9_rank6\eval_v8_blender_val.json")) {
    Run-Step-Retry "eval_v8_blender_val" $py "exp_v9_rank6/eval_v9_suite.py --name v8_blender_val --pred_dir checkpoints/HR_3D_Blender_ACD/oof_preds --subset val --run_ts 1 --ts_cache_dir exp_v9_rank6/ts_eval_cache/v8_blender_val --out_json exp_v9_rank6/eval_v8_blender_val.json"
} else {
    "=== SKIP eval_v8_blender_val (already done) ===" | Tee-Object -FilePath $log -Append
}

if (-not (Test-Path "$root\exp_v9_rank6\eval_v8_blender_test.json")) {
    Run-Step-Retry "eval_v8_blender_test" $py "exp_v9_rank6/eval_v9_suite.py --name v8_blender_test --pred_dir checkpoints/HR_3D_Blender_ACD/test_preds --subset test --run_ts 1 --ts_cache_dir exp_v9_rank6/ts_eval_cache/v8_blender_test --out_json exp_v9_rank6/eval_v8_blender_test.json"
} else {
    "=== SKIP eval_v8_blender_test (already done) ===" | Tee-Object -FilePath $log -Append
}

if (-not (Test-Path "$root\exp_v9_rank6\eval_v8_axial_val.json")) {
    Run-Step-Retry "eval_v8_axial_val" $py "exp_v9_rank6/eval_v9_suite.py --name v8_axial_val --pred_dir checkpoints/HR_25D_Axial_DualWin/val_preds --subset val --run_ts 1 --ts_cache_dir exp_v9_rank6/ts_eval_cache/v8_axial_val --out_json exp_v9_rank6/eval_v8_axial_val.json"
} else {
    "=== SKIP eval_v8_axial_val (already done) ===" | Tee-Object -FilePath $log -Append
}

Run-Step-Retry "build_ts_masks_train" $py_ts "exp_v9_rank6/build_ts_masks.py --subset train --fast 1" 10

"=== ALL PHASE 1 JOBS COMPLETED ===" | Tee-Object -FilePath $log -Append
