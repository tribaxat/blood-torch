#Requires -Version 7.4
# Compares the CUDA tensor subset (docs/cuda-tensors.md) with the CPU operators
# on the local GPU. Needs an NVIDIA GPU and driver, and fails with a message
# without them. Run it alone: it asks the driver for an impossible allocation.
# Writes the transcript and the hardware record to a new folder in runs/ and
# measures no time except the run total. Its second half builds CUDA tapes and
# compares their gradients with the CPU tape.
param(
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" })
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (!$smi) { throw 'No NVIDIA driver found (nvidia-smi is missing). This check needs a CUDA GPU and cannot run in CI.' }
$gpu = @(& nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,compute_cap --format=csv,noheader 2>&1)
if ($LASTEXITCODE -or !$gpu.Count -or "$gpu" -match 'failed|error|No devices') { throw "No usable NVIDIA GPU: $gpu" }
$found = Resolve-Path -LiteralPath $Cuda -ErrorAction SilentlyContinue
if (!$found -or !(Test-Path -LiteralPath "$($found.Path)/bin/x86_64/cublas64_13.dll")) { throw "CUDA 13 toolkit not found at '$Cuda' (cublas64_13.dll missing). Set BLOODTORCH_CUDA or pass -Cuda." }
$cudaRoot = $found.Path
# On Windows the compute-process list also names desktop apps, so judge the load instead.
$load = @(1..4 | ForEach-Object { Start-Sleep -Milliseconds 250; [int](& nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) })
if (($load | Measure-Object -Maximum).Maximum -ge 40) { throw "The GPU is busy (utilization $($load -join ',')%). Run this check alone: free memory is part of it." }
. "$root/scripts/windows.ps1"
# A count only: names and paths of other programs are private to the machine.
$busy = @(& nvidia-smi --query-compute-apps=pid --format=csv,noheader).Count
$old = $env:Path,$env:LIB,$env:BLOOD_CC
$dir = (New-Item -ItemType Directory -Path "$root/runs/cuda-tensors-$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -notin 'workspace.blood','package.blood','checks.blood' -and $_.Name -notlike '*_tests.blood' } | Copy-Item -Destination "$dir/lib"
Get-ChildItem "$root/gpu/*.blood" -File | Where-Object { $_.Name -notin 'main.blood','package.blood' } | Copy-Item -Destination "$dir/lib"
Get-Content "$root/gpu/package.blood" | Where-Object { $_ -notmatch 'entry:' } | Set-Content "$dir/lib/package.blood" -Encoding ascii
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
'Package { name: "cuda_tensors", entry: "cuda_tensors.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [.Scheduler], allow_ffi: true }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
Copy-Item "$PSScriptRoot/cuda-tensors.blood.txt" "$dir/app/main.blood"
Copy-Item "$PSScriptRoot/cuda-cache.blood.txt" "$dir/lib/cache_fixture.blood"
$meta = [ordered]@{
    revision = git -C $root rev-parse HEAD
    dirty = [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
    gpu = ($gpu -join ';')
    gpu_columns = 'name, driver_version, memory.total, memory.used, compute_cap'
    other_compute_processes_before = $busy
    cuda_toolkit = (Split-Path $cudaRoot -Leaf)
    nvcc_free_note = 'PTX is assembled by the driver at load; the toolkit supplies cublas64_13.dll only'
    blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
    os = [Environment]::OSVersion.VersionString
    program_sha256 = (Get-FileHash "$PSScriptRoot/cuda-tensors.blood.txt").Hash
    cache_fixture_sha256 = (Get-FileHash "$PSScriptRoot/cuda-cache.blood.txt").Hash
    library_sha256 = (Get-FileHash "$root/gpu/tensor_cuda.blood").Hash
    tape_sha256 = (Get-FileHash "$root/gpu/tensor_cuda_tape.blood").Hash
    tolerances = 'add, mul: bit-identical to the CPU (NaNs equal). sum: infinities, NaNs and zeros bit-identical, others within 2*n*2^-53*sum(|x|)+2^-23*|cpu|. A case passes only if the context counted the launch. matmul: 2*k*u/(1-k*u)*sum(|a||b|), u=2^-24, per element. Gradients and forward values of a graph: within 2*gamma*A+2^-23*|cpu| per element, gamma=L*u/(1-L*u), u=2^-24, A the CPU result from absolute inputs, L the declared bound of the case on terms per element, non-finite values bit-identical; a second backward doubles every gradient bit for bit. Memory: context count exact, free-memory drift at most 64 MiB.'
}
Push-Location $dir
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$cudaRoot/bin/x86_64;$cudaRoot/bin;$env:Path"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$dir;$cudaRoot\lib\x64;$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    @('LIBRARY cublas64_13.dll','EXPORTS','cublasCreate_v2','cublasDestroy_v2','cublasSetStream_v2','cublasSgemm_v2','cublasSgemmStridedBatched') | Set-Content cublas.def -Encoding ascii
    & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:cublas.def /out:cublas.lib | Out-Null
    blood check | Out-Null
    blood build cuda_tensors.main --release -o check.exe | Out-Null
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $PSNativeCommandUseErrorActionPreference = $false
    $lines = @(& ./check.exe 2>&1)
    $code = $LASTEXITCODE
    $meta.run_seconds = [math]::Round($watch.Elapsed.TotalSeconds,1)
} finally {
    Pop-Location
    $env:Path,$env:LIB,$env:BLOOD_CC = $old
}
$lines | Set-Content "$dir/raw.txt"
$meta.exit_code = $code
$meta.gpu_after = ((& nvidia-smi --query-gpu=memory.used --format=csv,noheader) -join ';')
$cases = @($lines | Where-Object { "$_" -match '^case ' })
$meta.cases = $cases.Count
$meta.failed = @($cases | Where-Object { "$_" -notmatch ' pass dispatch=' }).Count
$meta.dispatch = @($cases | ForEach-Object { if ("$_" -match 'dispatch=(\S+)$') { $Matches[1] } } | Sort-Object | Group-Object | ForEach-Object { "$($_.Name)=$($_.Count)" })
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
[ordered]@{ meta = $meta; transcript = $lines } | ConvertTo-Json -Depth 10 | Set-Content "$dir/results.json"
$lines | Where-Object { "$_" -match "^(device|free_bytes)" } | ForEach-Object { Write-Host $_ }
$lines | Where-Object { "$_" -match 'FAIL|summary|error|failed' } | ForEach-Object { Write-Host $_ }
Write-Host "gpu=$($meta.gpu) cases=$($meta.cases) failed=$($meta.failed) dispatch=$($meta.dispatch -join ',') run_seconds=$($meta.run_seconds)"
$summary = @($lines -match '^summary ')
if ($code -ne 0 -or $meta.failed -ne 0 -or $meta.cases -ne 228 -or $summary.Count -ne 1 -or
    $summary[0] -ne "summary cases=$($meta.cases) failed=0 live_bytes_at_close=0") {
    throw "CUDA tensor check failed (exit $code)"
}
