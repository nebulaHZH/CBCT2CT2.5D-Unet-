# wait_th_then_train.ps1 -- when TH registration finishes, train TH on registered data.
# ASCII only (Windows PowerShell 5.1 reads .ps1 as ANSI).
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

$py    = 'D:\0_docs\huhengzhang\code\CBCT2CT_2.5D\.venv\Scripts\python.exe'
$reg   = 'D:\0_docs\huhengzhang\code\dataset\SynthRAD2025_Task2\cache256_reg'
$thdir = "$reg\train\n5\TH"
$rd    = 'D:\0_docs\huhengzhang\code\CBCT2CT_UNet'
$need  = 258

Write-Output "[wait] watching $thdir for $need files"
while ($true) {
    $n = (Get-ChildItem $thdir -Filter *.npy -ErrorAction SilentlyContinue | Measure-Object).Count
    if ($n -ge $need) { Write-Output "[wait] TH registration complete: $n"; break }
    Start-Sleep -Seconds 300
}

# give the last file a moment to flush
Start-Sleep -Seconds 30

if (Test-Path "$rd\checkpoints\TH_reg_w1\best.pt") {
    Write-Output "[skip] TH_reg_w1 already trained"
    exit 0
}

$argv = @('-u','train_unet.py','--cache_dir',$reg,'--spatial_size','256',
  '--split_file','splits\seed42_2025_TH.json','--anatomy','TH','--in_channels','5',
  '--num_steps','6000','--batch_size','4','--num_workers','4',
  '--model','comp','--encoder','resnet34','--encoder_lr','1e-4','--lr','2e-4',
  '--base_ch','64','--num_res_units','2',
  '--hf_weight','0.15','--ms_weight','0.3','--ce_weight','0.1',
  '--perc_weight','0.02','--ssim_weight','0.1',
  '--soft_tissue_weight','1.0','--augment_mode','v2',
  '--eval_every','1500','--log_every','100','--exp_name','TH_reg_w1')

Write-Output "[train] TH start $(Get-Date -Format 'HH:mm')"
$p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $rd `
     -NoNewWindow -PassThru -Wait `
     -RedirectStandardOutput "$rd\experiments\train_TH_reg_w1.log" `
     -RedirectStandardError  "$rd\experiments\train_TH_reg_w1.err.log"
Write-Output "[train] TH done exit=$($p.ExitCode) $(Get-Date -Format 'HH:mm')"
