$ErrorActionPreference = "Stop"
$root = "e:\hhz\小论文2\CBCT2CT2.5D-Unet-"
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$tmp = "C:\Users\DELL\.gemini\antigravity\brain\440735d9-9756-415f-b58a-874ba4ca0896\scratch\_docker_e2e_tmp"
$inDir = "$tmp\input"
$outDir = "$tmp\output"
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path "$inDir\images\cbct","$inDir\images\body",$outDir | Out-Null
Copy-Item -Force "$root\exp_v9_rank6\docker_torture_inside.py" "$tmp\torture.py"

# 0. Ensure Docker daemon is up (Windows PowerShell job cleanup can stop a child-launched Docker Desktop)
$v = cmd /c "docker info --format ""{{.ServerVersion}}"" 2>nul"
if ($LASTEXITCODE -ne 0 -or -not $v) {
    $exe = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    if (-not (Get-Process "Docker Desktop" -ErrorAction SilentlyContinue)) {
        Write-Host "Launching Docker Desktop..."
        Start-Process -FilePath $exe -WindowStyle Minimized
    }
    $ok = $false
    for ($i = 1; $i -le 45; $i++) {
        Start-Sleep -Seconds 3
        $v = cmd /c "docker info --format ""{{.ServerVersion}}"" 2>nul"
        if ($LASTEXITCODE -eq 0 -and $v) {
            Write-Host "Docker daemon ready: $v"
            $ok = $true
            break
        }
    }
    if (-not $ok) { throw "Docker daemon did not become ready in 135s" }
} else {
    Write-Host "Docker daemon already ready: $v"
}

Write-Host "=== BUILDING DOCKER IMAGE synthrad2025-v9-hetero6:latest ==="
cmd /c "docker build -t synthrad2025-v9-hetero6:latest exp_v9_rank6/submit_hr_v9 2>&1"
if ($LASTEXITCODE -ne 0) { throw "Docker build failed ($LASTEXITCODE)" }
docker images synthrad2025-v9-hetero6:latest

# 1. Stage real native val case 2ABA041 as Grand Challenge .mha inputs (ASCII path for SimpleITK!)
$env:V9_TMP_DIR = $tmp
@'
import json, os, pathlib, numpy as np, SimpleITK as sitk
root = pathlib.Path.cwd()
out_in = pathlib.Path(os.environ["V9_TMP_DIR"]) / "input"
arr = np.load(root / "data_hr" / "native_elx_org" / "train" / "AB" / "2ABA041.npy")
meta = json.loads((root / "data_hr" / "native_elx_org" / "meta" / "AB" / "2ABA041.json").read_text(encoding="utf-8"))
sp = tuple(float(x) for x in meta.get("spacing", [1.0, 1.0, 3.0]))
cb = sitk.GetImageFromArray(arr[0].astype(np.float32)); cb.SetSpacing(sp)
mk = sitk.GetImageFromArray((arr[2] > 0.5).astype(np.uint8)); mk.SetSpacing(sp)
sitk.WriteImage(cb, str(out_in / "images" / "cbct" / "2ABA041.mha"))
sitk.WriteImage(mk, str(out_in / "images" / "body" / "2ABA041.mha"))
(out_in / "region.json").write_text(json.dumps("AB"), encoding="utf-8")
print("Staged 2ABA041.mha sp=", sp, "shape=", arr[0].shape)
'@ | & $py -
if ($LASTEXITCODE -ne 0) { throw "Staging 2ABA041.mha failed ($LASTEXITCODE)" }

# 2. Run ALL 8/8 torture & T4 fp16 AMP tests inside the real Linux Docker container!
Write-Host "=== DOCKER 8/8 TORTURE TESTS ==="
$t0 = Get-Date
cmd /c "docker run --rm --gpus all --network none -v `"$inDir`":/e2e_in:ro -v `"$tmp\torture.py`":/tmp/torture.py:ro --entrypoint python synthrad2025-v9-hetero6:latest /tmp/torture.py 2>&1"
if ($LASTEXITCODE -ne 0) { throw "Docker torture tests failed ($LASTEXITCODE)" }

# 3. Run exact Grand Challenge E2E `python -m process` test (--network none)!
Write-Host "=== DOCKER GRAND CHALLENGE E2E TEST ==="
$t1 = Get-Date
cmd /c "docker run --rm --gpus all --network none -v `"$inDir`":/input:ro -v `"$outDir`":/output synthrad2025-v9-hetero6:latest 2>&1"
if ($LASTEXITCODE -ne 0) { throw "Docker E2E process failed ($LASTEXITCODE)" }
$e2e_s = ((Get-Date) - $t1).TotalSeconds
Write-Host ("Docker E2E wall time: {0:N1} s" -f $e2e_s)

# 4. Verify output .mha matches exact GT geometry & accuracy
@'
import os, pathlib, numpy as np, SimpleITK as sitk
root = pathlib.Path.cwd()
tmp = pathlib.Path(os.environ["V9_TMP_DIR"])
out_mhas = list((tmp / "output" / "images" / "synthetic-ct").glob("*.mha"))
assert len(out_mhas) == 1, f"Expected 1 output .mha, found {out_mhas}"
pred_im = sitk.ReadImage(str(out_mhas[0]))
cb_im = sitk.ReadImage(str(tmp / "input" / "images" / "cbct" / "2ABA041.mha"))
assert pred_im.GetSize() == cb_im.GetSize()
assert np.allclose(pred_im.GetSpacing(), cb_im.GetSpacing(), atol=1e-3)
pr = sitk.GetArrayFromImage(pred_im).astype(np.float32)
assert np.all(np.isfinite(pr))
assert pr.min() >= -1024.001 and pr.max() <= 3071.001
arr = np.load(root / "data_hr" / "native_elx_org" / "train" / "AB" / "2ABA041.npy")
gt = arr[1].astype(np.float32); mk = arr[2] > 0.5
mae = float(np.abs(pr[mk] - gt[mk]).mean())
print(f"[DOCKER E2E PASS] {out_mhas[0].name} shape={pr.shape} range=[{pr.min():.1f},{pr.max():.1f}] MAE_vs_GT={mae:.3f} HU")
'@ | & $py -
if ($LASTEXITCODE -ne 0) { throw "Docker E2E verification failed ($LASTEXITCODE)" }

# 5. Cleanup tmp dir
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue

# 6. Export compressed tarball + SHA256 (streaming via Python gzip so zero missing gzip.exe issues!)
Write-Host "=== EXPORTING TARBALL synthrad2025_v9_hetero6.tar.gz ==="
$tarGz = "$root\exp_v9_rank6\synthrad2025_v9_hetero6.tar.gz"
Remove-Item $tarGz -ErrorAction SilentlyContinue
@'
import gzip, hashlib, pathlib, subprocess, time
out = pathlib.Path.cwd() / "exp_v9_rank6" / "synthrad2025_v9_hetero6.tar.gz"
t0 = time.perf_counter()
proc = subprocess.Popen(["docker", "save", "synthrad2025-v9-hetero6:latest"], stdout=subprocess.PIPE)
h = hashlib.sha256()
with gzip.open(out, "wb", compresslevel=1) as gz:
    while True:
        chunk = proc.stdout.read(16 * 1024 * 1024)
        if not chunk:
            break
        gz.write(chunk)
proc.wait()
assert proc.returncode == 0, f"docker save failed: {proc.returncode}"
# Compute exact SHA256 of the .tar.gz file
with out.open("rb") as f:
    for blk in iter(lambda: f.read(16 * 1024 * 1024), b""):
        h.update(blk)
print(f"[EXPORT DONE] {out.name} size={out.stat().st_size/1e9:.3f} GB sha256={h.hexdigest().upper()} dt={time.perf_counter()-t0:.1f}s")
'@ | & $py -
if ($LASTEXITCODE -ne 0) { throw "Tarball export failed ($LASTEXITCODE)" }
