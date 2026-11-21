# 三部位微调：从 ALL_unetpp 联合权重出发，串行执行
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

$py = 'D:\0_docs\huhengzhang\code\CBCT2CT_2.5D\.venv\Scripts\python.exe'
$root = 'D:\0_docs\huhengzhang\code\CBCT2CT_UNet'
$d = Join-Path $root 'experiments'
$reg = 'D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2\cache256_org'
$init = 'checkpoints\ALL_unetpp\best.pt'

foreach ($anat in @('AB', 'HN', 'TH')) {
    $name = "${anat}_pp_ft"
    $log = Join-Path $d "train_$name.log"
    $err = Join-Path $d "train_$name.err.log"
    $argv = @('-u', 'train_unet.py',
        '--cache_dir', $reg, '--spatial_size', '256',
        '--anatomy', $anat, '--split_file', "splits\seed42_2025_$anat.json", '--in_channels', '5',
        '--num_steps', '6000', '--batch_size', '4', '--num_workers', '3',
        '--model', 'comp', '--encoder', 'unetpp', '--deep_sup', '--deep_sup_weight', '0.5',
        '--init_ckpt', $init,
        '--encoder_lr', '5e-5', '--lr', '1e-4',
        '--base_ch', '64', '--num_res_units', '2',
        '--hf_weight', '0.15', '--ms_weight', '0.3', '--ce_weight', '0.1',
        '--perc_weight', '0.02', '--ssim_weight', '0.1',
        '--soft_tissue_weight', '1.0', '--augment_mode', 'v2',
        '--eval_every', '1500', '--log_every', '200', '--exp_name', $name)
    $p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root `
        -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError $err
    Write-Output "[$name] started pid=$($p.Id) at $(Get-Date -Format 'HH:mm')"
    Wait-Process -Id $p.Id -ErrorAction SilentlyContinue
    Write-Output "[$name] finished at $(Get-Date -Format 'HH:mm')"
}
Write-Output "ALL FINETUNES DONE at $(Get-Date -Format 'HH:mm')"
