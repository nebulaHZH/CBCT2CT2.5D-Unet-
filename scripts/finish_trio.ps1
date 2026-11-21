# 补完三部位官方口径模型：等 AB_edge2 结束后，串行训练 HN -> TH
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

$py = 'D:\0_docs\huhengzhang\code\CBCT2CT_2.5D\.venv\Scripts\python.exe'
$root = 'D:\0_docs\huhengzhang\code\CBCT2CT_UNet'
$d = Join-Path $root 'experiments'
$reg = 'D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2\cache256_org'

# 等当前 AB_edge2 进程退出（按进程，不按 checkpoint）
$p = Get-Process -Id 26880 -ErrorAction SilentlyContinue
if ($p) { Wait-Process -Id 26880 -Timeout 14400 -ErrorAction SilentlyContinue }
Write-Output "AB_edge2 finished at $(Get-Date -Format 'HH:mm')"

function RunExp($anat, $name) {
    $log = Join-Path $d "train_$name.log"
    $err = Join-Path $d "train_$name.err.log"
    $argv = @('-u', 'train_unet.py',
        '--cache_dir', $reg, '--spatial_size', '256',
        '--split_file', "splits\seed42_2025_$anat.json", '--anatomy', $anat, '--in_channels', '5',
        '--num_steps', '6000', '--batch_size', '4', '--num_workers', '3',
        '--model', 'comp', '--encoder', 'resnet34',
        '--encoder_lr', '1e-4', '--lr', '2e-4',
        '--base_ch', '64', '--num_res_units', '2',
        '--hf_weight', '0.15', '--ms_weight', '0.3', '--ce_weight', '0.1',
        '--perc_weight', '0.02', '--ssim_weight', '0.1',
        '--soft_tissue_weight', '1.0', '--augment_mode', 'v2',
        '--eval_every', '1500', '--log_every', '100', '--exp_name', $name)
    $proc = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root `
        -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError $err
    Write-Output "[$name] started pid=$($proc.Id) at $(Get-Date -Format 'HH:mm')"
    return $proc
}

$h = RunExp 'HN' 'HN_org2'
Wait-Process -Id $h.Id -ErrorAction SilentlyContinue
Write-Output "HN done at $(Get-Date -Format 'HH:mm')"

$t = RunExp 'TH' 'TH_org2'
Wait-Process -Id $t.Id -ErrorAction SilentlyContinue
Write-Output "TH done at $(Get-Date -Format 'HH:mm')"
Write-Output "ALL DONE"
