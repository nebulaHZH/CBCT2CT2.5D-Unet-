$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\exp_v9_rank6\logs\phase4_full156.log"
New-Item -ItemType Directory -Force -Path "$root\exp_v9_rank6\logs" | Out-Null

function Run-Step-Retry($label, $exe, $argsList, $maxTries = 3) {
    for ($try = 1; $try -le $maxTries; $try++) {
        $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        "=== [$ts] START $label (try $try/$maxTries) ===" | Tee-Object -FilePath $log -Append
        cmd /c "`"$exe`" $argsList 2>&1" | Tee-Object -FilePath $log -Append
        $ec = $LASTEXITCODE
        $ts2 = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        "=== [$ts2] END $label (try $try, exit=$ec) ===" | Tee-Object -FilePath $log -Append
        if ($ec -eq 0) { return }
        Start-Sleep -Seconds 5
    }
    Write-Error "$label failed after $maxTries retries"
    exit 1
}

$views = "exp_v9_rank6/checkpoints/exp91_axial_anatft exp_v9_rank6/checkpoints/exp91_coronal_anatft exp_v9_rank6/checkpoints/exp91_sagittal_anatft exp_v9_rank6/checkpoints/exp92_saconvnext_axial exp_v9_rank6/checkpoints/exp94_saconvnext_coronal exp_v9_rank6/checkpoints/exp94_saconvnext_sagittal"
$tag = "exp94_anatgate_6view_full156"

Run-Step-Retry "train_$tag" $py "exp_v9_rank6/train_anatgate_3d_refiner.py --view_dirs $views --train_subset val_test --run_test 0 --teacher25d_ckpt exp_v9_rank6/checkpoints/teacher_25d/best.pt --anat_feat_w 0.012 --anat_logit_w 0.003 --oar_bnd_w 0.16 --oar_mean_w 0.18 --mse_w 4.0 --steps_per_fold 2000 --ckpt_dir exp_v9_rank6/checkpoints/$tag --out_json exp_v9_rank6/$tag.json" 3

"=== PHASE 4 FULL-156 REFINER COMPLETED ===" | Tee-Object -FilePath $log -Append
