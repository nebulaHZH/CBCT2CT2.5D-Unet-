param(
    [Parameter(Mandatory=$true)][string]$ExpName,
    [Parameter(Mandatory=$true)][string]$OutDir,
    [Parameter(Mandatory=$true)][string]$OutJson,
    [Parameter(Mandatory=$true)][string]$TsCacheDir,
    [string]$CoarsePredsDir = "exp_v10_top3_axial/_tmp/coarse3d_preds_618",
    [string]$ExtraArgs = "",
    [int]$NumSteps = 8000,
    [int]$EvalEvery = 2000,
    [int]$MaxRetries = 60
)

$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv_ts\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"

$baseArgs = @(
    "$root\exp_v10_top3_axial\train_c2f_axial.py",
    "--exp_name", $ExpName,
    "--out_dir", $OutDir,
    "--coarse_preds_dir", $CoarsePredsDir,
    "--num_steps", "$NumSteps", "--eval_every", "$EvalEvery"
)
if ($ExtraArgs) { $baseArgs += ($ExtraArgs -split '\s+') }

$ok = $false
for ($try = 1; $try -le $MaxRetries; $try++) {
    Write-Host "=== [$ExpName] Attempt $try/$MaxRetries ==="
    & $py @baseArgs
    if ($LASTEXITCODE -eq 0 -and (Test-Path "$root\$OutDir\val_eval.json")) {
        $ok = $true
        break
    }
    Write-Host "  [WARN] exit=$LASTEXITCODE; sleeping 3s and resuming..."
    Start-Sleep -Seconds 3
}
if (-not $ok) { Write-Error "[$ExpName] failed after $MaxRetries attempts"; exit 1 }

Write-Host "=== [$ExpName] Running full val (n=78) TotalSegmentator evaluation ==="
for ($r = 1; $r -le 8; $r++) {
    & "$root\.venv\Scripts\python.exe" "$root\exp_v9_rank6\run_ts_eval_resumable.py" `
        --name "${ExpName}_val" `
        --pred_dir "$OutDir/val_preds" `
        --subset val `
        --ts_cache_dir $TsCacheDir `
        --out_json $OutJson
    if ($LASTEXITCODE -eq 0 -and (Test-Path "$root\$OutJson")) {
        Write-Host "=== [$ExpName] ALL DONE! ==="
        exit 0
    }
    Start-Sleep -Seconds 3
}
exit 1
