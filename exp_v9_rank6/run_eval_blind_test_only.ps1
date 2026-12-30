$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$py_ts = "$root\.venv_ts\Scripts\python.exe"
$log = "$root\exp_v9_rank6\logs\phase4_gate_eval_only.log"
New-Item -ItemType Directory -Force -Path "$root\exp_v9_rank6\logs" | Out-Null

# Keep Windows DLL / commit charge minimal for nnUNetv2 spawn workers
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:CUDA_MODULE_LOADING = "LAZY"

$subjs_json = "$root\exp_v9_rank6\_test_subjects.json"
& $py -c "import json, pathlib; sp=json.loads(pathlib.Path('splits/seed42_2025_ALL.json').read_text()); pathlib.Path('exp_v9_rank6/_test_subjects.json').write_text(json.dumps(sorted(sp['test'])))"

$ok = $false
for ($try = 1; $try -le 8; $try++) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    "=== [$ts] START eval_ts_worker_test (try $try/8) ===" | Tee-Object -FilePath $log -Append
    cmd /c "`"$py_ts`" exp_v9_rank6/eval_ts_worker.py --pred_dir exp_v9_rank6/checkpoints/exp94_anatgate_6view/test_preds --subjects_json exp_v9_rank6/_test_subjects.json --native_dir data_hr/native_elx_org --ts_masks_dir exp_v9_rank6/ts_masks --out_json exp_v9_rank6/_ts_test_tmp.json --fast 1 --cache_seg_dir exp_v9_rank6/ts_eval_cache/exp94_anatgate_6view_test 2>&1" | Tee-Object -FilePath $log -Append
    $ec = $LASTEXITCODE
    $ts2 = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    "=== [$ts2] END eval_ts_worker_test (try $try, exit=$ec) ===" | Tee-Object -FilePath $log -Append
    if ($ec -eq 0) { $ok = $true; break }
    Start-Sleep -Seconds 3
}
if (-not $ok) {
    Write-Error "eval_ts_worker_test failed after 8 tries"
    exit 1
}

# Now run eval_v9_suite.py which reads all 78 cached TS masks in < 2 min!
cmd /c "`"$py`" exp_v9_rank6/eval_v9_suite.py --name exp94_anatgate_6view_test --pred_dir exp_v9_rank6/checkpoints/exp94_anatgate_6view/test_preds --subset test --run_ts 1 --ts_cache_dir exp_v9_rank6/ts_eval_cache/exp94_anatgate_6view_test --out_json exp_v9_rank6/eval_exp94_anatgate_6view_test.json 2>&1" | Tee-Object -FilePath $log -Append
$ec2 = $LASTEXITCODE
Remove-Item "$root\exp_v9_rank6\_test_subjects.json","$root\exp_v9_rank6\_ts_test_tmp.json" -ErrorAction SilentlyContinue
if ($ec2 -ne 0) {
    Write-Error "eval_v9_suite failed with exit code $ec2"
    exit $ec2
}
"=== BLIND TEST GATE EVAL COMPLETED ===" | Tee-Object -FilePath $log -Append
