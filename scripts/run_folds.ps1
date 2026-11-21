# run_folds.ps1 -- AB 5-fold training, sequential (Start-Process, no stderr trap).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_folds.ps1
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

$py    = 'D:\0_docs\huhengzhang\code\CBCT2CT_2.5D\.venv\Scripts\python.exe'
$cache = 'D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2\cache256'
$rd    = Split-Path -Parent $PSScriptRoot
Set-Location $rd

foreach ($k in 0..4) {
    $name = "AB_fold$k"
    $log  = "$rd\experiments\train_$name.log"
    $err  = "$rd\experiments\train_$name.err.log"
    if (Test-Path "$rd\checkpoints\$name\best.pt") {
        Write-Output "[skip] $name already has best.pt"
        continue
    }
    $argv = @('-u','train_unet.py','--cache_dir',$cache,'--spatial_size','256',
              '--split_file',"splits\folds_AB\fold$k.json",'--anatomy','AB',
              '--in_channels','5','--num_steps','6000','--batch_size','4','--num_workers','4',
              '--model','comp','--encoder','resnet34','--encoder_lr','1e-4','--lr','2e-4',
              '--base_ch','64','--num_res_units','2',
              '--hf_weight','0.15','--ms_weight','0.3','--ce_weight','0.1',
              '--perc_weight','0.02','--ssim_weight','0.1',
              '--soft_tissue_weight','2.0','--augment_mode','v2',
              '--eval_every','1500','--log_every','100','--exp_name',$name,'--no_test_at_end')
    Write-Output "===== $name start $(Get-Date -Format 'HH:mm:ss') ====="
    $p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $rd `
         -NoNewWindow -PassThru -Wait `
         -RedirectStandardOutput $log -RedirectStandardError $err
    Write-Output "===== $name done exit=$($p.ExitCode) $(Get-Date -Format 'HH:mm:ss') ====="
}
Write-Output "[all folds done]"
