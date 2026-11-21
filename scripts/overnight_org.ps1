# Overnight orchestration: official-parameter registration + retraining for AB/HN/TH.
# Registration runs on CPU, training on GPU, so they overlap.
$ErrorActionPreference = "Continue"

$py = 'D:\0_docs\huhengzhang\code\CBCT2CT_2.5D\.venv\Scripts\python.exe'
$root = 'D:\0_docs\huhengzhang\code\CBCT2CT_UNet'
$base = 'D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2'
$org = Join-Path $base 'cache256_org\train\n5'
$logdir = Join-Path $root 'experiments'
$regScript = 'C:\Users\1407-left-1\.dsh\im\_reg_org_shard.py'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

function Wait-Cache($anat, $target) {
    while ($true) {
        $n = (Get-ChildItem (Join-Path $org $anat) -Filter '*.npy' -ErrorAction SilentlyContinue | Measure-Object).Count
        if ($n -ge $target) { Write-Output "[$anat] cache ready: $n"; return }
        Start-Sleep -Seconds 120
    }
}

function Start-Reg($anat, $nshards) {
    $procs = @()
    for ($i = 0; $i -lt $nshards; $i++) {
        $log = Join-Path $logdir "reg_org_${anat}_s$i.log"
        $err = Join-Path $logdir "reg_org_${anat}_s$i.err.log"
        $a = @('-u', $regScript, '--region', $anat, '--shard', "$i", '--nshards', "$nshards", '--threads', '4')
        $procs += Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $root -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError $err
    }
    Write-Output "[$anat] registration started: $($procs.Count) shards"
    return $procs
}

function Train($anat, $waitPids) {
    foreach ($p in $waitPids) { if ($p) { Wait-Process -Id $p.Id -ErrorAction SilentlyContinue } }
    $log = Join-Path $logdir "train_${anat}_org.log"
    $err = Join-Path $logdir "train_${anat}_org.err.log"
    $a = @('-u', 'train_unet.py',
        '--cache_dir', (Join-Path $base 'cache256_org'), '--spatial_size', '256',
        '--split_file', "splits\seed42_2025_$anat.json", '--anatomy', $anat, '--in_channels', '5',
        '--num_steps', '6000', '--batch_size', '4', '--num_workers', '3',
        '--model', 'comp', '--encoder', 'resnet34', '--encoder_lr', '1e-4', '--lr', '2e-4',
        '--base_ch', '64', '--num_res_units', '2',
        '--hf_weight', '0.15', '--ms_weight', '0.3', '--ce_weight', '0.1',
        '--perc_weight', '0.02', '--ssim_weight', '0.1',
        '--soft_tissue_weight', '1.0', '--augment_mode', 'v2',
        '--eval_every', '1500', '--log_every', '100', '--exp_name', "${anat}_org") -join ' '
    $p = Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $root -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError $err
    Write-Output "[$anat] training started pid=$($p.Id)"
    return $p
}

Write-Output "=== overnight orchestration start $(Get-Date -Format 'HH:mm') ==="

# 1. AB registration is already running (started externally); wait for it.
Wait-Cache 'AB' 250

# 2. Start AB training (GPU) and HN registration (CPU) together.
$abTrain = Train 'AB' @()
Start-Sleep -Seconds 30
$hnProcs = Start-Reg 'HN' 3

# 3. Wait for HN registration, kick off TH registration.
Wait-Cache 'HN' 250
$thProcs = Start-Reg 'TH' 3

# 4. Wait for TH registration, then run HN then TH training (GPU serial, after AB).
Wait-Cache 'TH' 250
$hnTrain = Train 'HN' @($abTrain)
$thTrain = Train 'TH' @($hnTrain)

Write-Output "=== all started; AB -> HN -> TH training queue is running $(Get-Date -Format 'HH:mm') ==="
Wait-Process -Id $thTrain.Id -ErrorAction SilentlyContinue
Write-Output "=== overnight orchestration finished $(Get-Date -Format 'HH:mm') ==="
