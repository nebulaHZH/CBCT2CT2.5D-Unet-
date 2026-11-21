# 三部位统一重训：官方配准数据 + ImageNet 预训练
# 顺序执行（GPU 串行）：AB -> HN -> TH
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

$py = 'D:\0_docs\huhengzhang\code\CBCT2CT_2.5D\.venv\Scripts\python.exe'
$root = 'D:\0_docs\huhengzhang\code\CBCT2CT_UNet'
$d = Join-Path $root 'experiments'
$reg = 'D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2\cache256_org'

function RunExp($anat) {
    $name = "${anat}_org_pre"
    $log = Join-Path $d "train_$name.log"
    $err = Join-Path $d "train_$name.err.log"
    $argv = @('-u', 'train_unet.py',
        '--cache_dir', $reg, '--spatial_size', '256',
        '--split_file', "splits\seed42_2025_$anat.json", '--anatomy', $anat, '--in_channels', '5',
        '--num_steps', '6000', '--batch_size', '4', '--num_workers', '3',
        '--model', 'comp', '--encoder', 'resnet34', '--pretrained',
        '--encoder_lr', '1e-4', '--lr', '2e-4',
        '--base_ch', '64', '--num_res_units', '2',
        '--hf_weight', '0.15', '--ms_weight', '0.3', '--ce_weight', '0.1',
        '--perc_weight', '0.02', '--ssim_weight', '0.1',
        '--soft_tissue_weight', '1.0', '--augment_mode', 'v2',
        '--eval_every', '1500', '--log_every', '100', '--exp_name', $name)
    $p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $root `
        -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError $err
    Write-Output "[$name] started pid=$($p.Id) at $(Get-Date -Format 'HH:mm')"
    return $p
}

foreach ($anat in @('AB', 'HN', 'TH')) {
    $p = RunExp $anat
    Wait-Process -Id $p.Id -ErrorAction SilentlyContinue
    Write-Output "[${anat}_org_pre] finished at $(Get-Date -Format 'HH:mm')"
}
Write-Output "ALL DONE at $(Get-Date -Format 'HH:mm')"
