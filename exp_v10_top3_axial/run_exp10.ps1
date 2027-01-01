param(
    [Parameter(Mandatory=$true)][string]$ExpName,
    [Parameter(Mandatory=$true)][string]$OutDir,
    [Parameter(Mandatory=$true)][string]$OutJson,
    [Parameter(Mandatory=$true)][string]$TsCacheDir,
    [string]$ExtraArgs = "",
    [int]$NumSteps = 4000,
    [int]$EvalEvery = 2000,
    [int]$GradAccum = 2,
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
    "$root\exp_v10_top3_axial\train_fullz_axial.py",
    "--exp_name", $ExpName,
    "--out_dir", $OutDir,
    "--init_ckpt", "exp_v9_rank6/checkpoints/exp92_saconvnext_axial/best_mae.pt",
    "--teacher25d_ckpt", "exp_v9_rank6/checkpoints/teacher_25d/best.pt",
    "--patch_xy", "512", "--slab_d", "4", "--grad_accum", "$GradAccum",
    "--num_steps", "$NumSteps", "--eval_every", "$EvalEvery", "--warmup_steps", "200",
    "--lr", "3.0e-5", "--encoder_lr", "1.0e-5", "--new_lr", "4.0e-4", "--freeze_bn", "1", "--tight_full_fov", "1", "--ema_decay", "0.996",
    "--mse_w", "0.5", "--num_workers", "0", "--resume", "1", "--disable_cudnn", "0"
)
if ($ExtraArgs) {
    $baseArgs += ($ExtraArgs -split '\s+')
}

$ok = $false
for ($try = 1; $try -le $MaxRetries; $try++) {
    Write-Host "=== [$ExpName] Attempt $try/$MaxRetries (.venv_ts torch 2.6.0 + cuDNN ON) ==="
    & $py @baseArgs
    $ec = $LASTEXITCODE
    if ($ec -eq 0 -and (Test-Path "$root\$OutDir\val_eval.json")) {
        $ok = $true
        break
    }
    Write-Host "  [WARN] attempt $try exited with code $ec; sleeping 5s and resuming from latest.pt..."
    Start-Sleep -Seconds 5
}
if (-not $ok) {
    Write-Error "[$ExpName] Failed after $MaxRetries attempts!"
    exit 1
}

Write-Host "=== [$ExpName] Running full val (n=78) TotalSegmentator evaluation ==="
& $py "$root\exp_v9_rank6\run_ts_eval_resumable.py" `
    --name "${ExpName}_val" `
    --pred_dir "$OutDir/val_preds" `
    --subset val `
    --ts_cache_dir $TsCacheDir `
    --out_json $OutJson
Write-Host "=== [$ExpName] ALL DONE (exit=$LASTEXITCODE) ==="
exit $LASTEXITCODE
