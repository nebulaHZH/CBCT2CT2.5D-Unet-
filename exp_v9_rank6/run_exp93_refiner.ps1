param(
    [switch]$IncludeSAConvNeXt
)
$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\exp_v9_rank6\logs\exp93_refiner.log"
New-Item -ItemType Directory -Force -Path "$root\exp_v9_rank6\logs" | Out-Null

function Run-Step($label, $exe, $argsList) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    "=== [$ts] START $label ===" | Tee-Object -FilePath $log -Append
    cmd /c "`"$exe`" $argsList 2>&1" | Tee-Object -FilePath $log -Append
    $ec = $LASTEXITCODE
    $ts2 = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    "=== [$ts2] END $label (exit=$ec) ===" | Tee-Object -FilePath $log -Append
    if ($ec -ne 0) {
        Write-Error "$label failed with exit code $ec"
        exit $ec
    }
}

$views = "exp_v9_rank6/checkpoints/exp91_axial_anatft exp_v9_rank6/checkpoints/exp91_coronal_anatft exp_v9_rank6/checkpoints/exp91_sagittal_anatft"
$tag = "exp93_anatgate_3view"
if ($IncludeSAConvNeXt) {
    $views = "$views exp_v9_rank6/checkpoints/exp92_saconvnext_axial"
    $tag = "exp93_anatgate_4view"
}

Run-Step "train_$tag" $py "exp_v9_rank6/train_anatgate_3d_refiner.py --view_dirs $views --train_subset val --run_test 0 --teacher25d_ckpt exp_v9_rank6/checkpoints/teacher_25d/best.pt --anat_feat_w 0.012 --anat_logit_w 0.003 --oar_bnd_w 0.16 --oar_mean_w 0.18 --steps_per_fold 1800 --ckpt_dir exp_v9_rank6/checkpoints/$tag --out_json exp_v9_rank6/$tag.json"

Run-Step "eval_${tag}_val" $py "exp_v9_rank6/eval_v9_suite.py --name ${tag}_val --pred_dir exp_v9_rank6/checkpoints/$tag/oof_preds --subset val --run_ts 1 --ts_cache_dir exp_v9_rank6/ts_eval_cache/${tag}_val --out_json exp_v9_rank6/eval_${tag}_val.json"

"=== EXP 9.3 REFINER ($tag) COMPLETED ===" | Tee-Object -FilePath $log -Append
