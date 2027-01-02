param(
    [string]$Mode = "oof618",
    [string]$OutDir = "exp_v10_top3_axial/checkpoints/coarse3d_oof618",
    [string]$PredsDir = "exp_v10_top3_axial/_tmp/coarse3d_preds_618",
    [string]$EvalJson = "exp_v10_top3_axial/eval_coarse3d_val.json",
    [int]$Steps = 2500,
    [int]$MaxRetries = 25
)

$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv_ts\Scripts\python.exe"
$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"

# 1. Build cache once if missing
$nCache = (Get-ChildItem "$root\exp_v10_top3_axial\_tmp\coarse_cache_64x128x128" -Filter "*.npz" -ErrorAction SilentlyContinue).Count
if ($nCache -lt 774) {
    Write-Host "=== Caching 774 volumes at 64x128x128 (float16) ==="
    & $py "$root\exp_v10_top3_axial\coarse3d_prior.py" --mode cache
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# 2. Run 5-fold Coarse3D-PhysNet with auto-resume watchdog
for ($try = 1; $try -le $MaxRetries; $try++) {
    Write-Host "=== [Coarse3D $Mode] Attempt $try/$MaxRetries ==="
    & $py "$root\exp_v10_top3_axial\coarse3d_prior.py" `
        --mode $Mode --out_dir $OutDir --preds_dir $PredsDir --eval_json $EvalJson --steps $Steps
    if ($LASTEXITCODE -eq 0 -and (Test-Path "$root\$EvalJson")) {
        Write-Host "=== [Coarse3D $Mode] COMPLETE! ==="
        exit 0
    }
    Write-Host "  [WARN] exit=$LASTEXITCODE; sleeping 3s and resuming..."
    Start-Sleep -Seconds 3
}
exit 1
