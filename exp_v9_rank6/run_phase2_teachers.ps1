$ErrorActionPreference = "Continue"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\exp_v9_rank6\logs\phase2_teachers.log"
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

Run-Step "teacher_25d" $py "exp_v9_rank6/train_anat_teacher.py --mode 25d --steps 12000 --batch_size 8 --lr 3e-4 --eval_every 1000 --out_dir exp_v9_rank6/checkpoints/teacher_25d"

Run-Step "teacher_3d" $py "exp_v9_rank6/train_anat_teacher.py --mode 3d --steps 8000 --batch_size 4 --lr 3e-4 --eval_every 1000 --out_dir exp_v9_rank6/checkpoints/teacher_3d"

"=== ALL PHASE 2 TEACHERS COMPLETED ===" | Tee-Object -FilePath $log -Append
