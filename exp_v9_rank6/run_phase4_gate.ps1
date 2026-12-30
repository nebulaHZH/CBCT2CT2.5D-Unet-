$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\exp_v9_rank6\logs\phase4_gate.log"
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

Run-Step-Retry "blind_test_infer" $py "exp_v9_rank6/run_blind_test_gate.py" 4

Run-Step-Retry "eval_exp94_anatgate_6view_test" $py "exp_v9_rank6/eval_v9_suite.py --name exp94_anatgate_6view_test --pred_dir exp_v9_rank6/checkpoints/exp94_anatgate_6view/test_preds --subset test --run_ts 1 --ts_cache_dir exp_v9_rank6/ts_eval_cache/exp94_anatgate_6view_test --out_json exp_v9_rank6/eval_exp94_anatgate_6view_test.json" 4

"=== PHASE 4 BLIND TEST GATE COMPLETED ===" | Tee-Object -FilePath $log -Append
