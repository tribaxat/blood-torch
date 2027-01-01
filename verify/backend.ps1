#Requires -Version 7.4
# Checks the shared backend contract (docs/backend.md).
# Default: runs the CPU adapter tests of backend_contract_tests.blood and requires every one to execute and pass.
# -Gpu: also builds verify/backend-cuda.blood.txt against the staged library and runs it on the local
# GPU. That fixture compares the CUDA adapter with the CPU adapter and tries missing devices, refused
# allocations and unsupported operations. Run the -Gpu part alone, with the gpu lock held.
# Results of the -Gpu part go to a new folder in runs/. Measures no time.
param(
    [switch]$Gpu,
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" })
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
$expectedTests = 8
$expectedCases = 32
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:LIB,$env:BLOOD_CC,$env:BLOOD_NO_VERDICT_CACHE
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:Path"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    $env:BLOOD_NO_VERDICT_CACHE = '1'
    Push-Location $root
    try {
        & "$root/.tools/bin/blood.exe" check | Out-Null
        if ($LASTEXITCODE) { throw 'Workspace check failed' }
        $listed = @(& "$root/.tools/bin/blood.exe" test --list 2>&1 | Where-Object { "$_" -match 'backend ' })
        if ($listed.Count -ne $expectedTests) { throw "Expected $expectedTests backend tests, found $($listed.Count)" }
        $out = @(& "$root/.tools/bin/blood.exe" test -k 'backend ' 2>&1)
        $code = $LASTEXITCODE
        $out | ForEach-Object { Write-Host $_ }
        $line = @($out | Where-Object { "$_" -match 'executed=\d+ passed=\d+ failed=\d+' })
        if ($code -ne 0 -or $line.Count -ne 1 -or "$($line[0])" -notmatch "executed=$expectedTests passed=$expectedTests failed=0 ") {
            throw "CPU backend tests failed or did not all run (exit $code)"
        }
    } finally { Pop-Location }
    if (!$Gpu) { Write-Host "backend CPU tests=$expectedTests passed"; return }

    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (!$smi) { throw 'No NVIDIA driver found (nvidia-smi is missing). -Gpu needs a CUDA GPU and cannot run in CI.' }
    $found = Resolve-Path -LiteralPath $Cuda -ErrorAction SilentlyContinue
    if (!$found -or !(Test-Path -LiteralPath "$($found.Path)/bin/x86_64/cublas64_13.dll")) { throw "CUDA 13 toolkit not found at '$Cuda' (cublas64_13.dll missing). Set BLOODTORCH_CUDA or pass -Cuda." }
    $cudaRoot = $found.Path
    $dir = (New-Item -ItemType Directory -Path "$root/runs/backend-$([guid]::NewGuid().ToString('n'))").FullName
    Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
    New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
    Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -notin 'workspace.blood','package.blood','checks.blood' -and $_.Name -notlike '*_tests.blood' } | Copy-Item -Destination "$dir/lib"
    Get-ChildItem "$root/gpu/*.blood" -File | Where-Object { $_.Name -notin 'main.blood','package.blood' } | Copy-Item -Destination "$dir/lib"
    Get-Content "$root/gpu/package.blood" | Where-Object { $_ -notmatch 'entry:' } | Set-Content "$dir/lib/package.blood" -Encoding ascii
    'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
    'Package { name: "cuda_backend", entry: "cuda_backend.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [.Scheduler], allow_ffi: true }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
    Copy-Item "$PSScriptRoot/backend-cuda.blood.txt" "$dir/app/main.blood"
    $env:Path = "$cudaRoot/bin/x86_64;$cudaRoot/bin;$env:Path"
    $env:LIB = "$dir;$cudaRoot\lib\x64;$env:LIB"
    Push-Location $dir
    try {
        @('LIBRARY cublas64_13.dll','EXPORTS','cublasCreate_v2','cublasDestroy_v2','cublasSetStream_v2','cublasSgemm_v2','cublasSgemmStridedBatched') | Set-Content cublas.def -Encoding ascii
        & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:cublas.def /out:cublas.lib | Out-Null
        & "$root/.tools/bin/blood.exe" check | Out-Null
        if ($LASTEXITCODE) { throw 'CUDA backend fixture check failed' }
        & "$root/.tools/bin/blood.exe" build cuda_backend.main --release -o check.exe | Out-Null
        if ($LASTEXITCODE) { throw 'CUDA backend fixture build failed' }
        $lines = @(& ./check.exe 2>&1)
        $code = $LASTEXITCODE
    } finally { Pop-Location }
    $lines | Set-Content "$dir/raw.txt"
    [ordered]@{
        revision = git -C $root rev-parse HEAD
        dirty = [bool](git -C $root status --porcelain)
        gpu = ((& nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader) -join ';')
        blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
        exit_code = $code
        program_sha256 = (Get-FileHash "$PSScriptRoot/backend-cuda.blood.txt").Hash
        adapter_sha256 = (Get-FileHash "$root/gpu/backend_cuda.blood").Hash
    } | ConvertTo-Json | Set-Content "$dir/results.json"
    $cases = @($lines | Where-Object { "$_" -match '^case ' })
    $failed = @($cases | Where-Object { "$_" -notmatch ' pass$' })
    $failed | ForEach-Object { Write-Host $_ }
    $summary = @($lines -match '^summary ')
    Write-Host "cuda backend cases=$($cases.Count) failed=$($failed.Count)"
    if ($code -ne 0 -or $failed.Count -or $cases.Count -ne $expectedCases -or $summary.Count -ne 1 -or
        $summary[0] -ne "summary cases=$($cases.Count) failed=0 live_bytes_at_close=0") {
        throw "CUDA backend check failed (exit $code)"
    }
} finally {
    $env:Path,$env:LIB,$env:BLOOD_CC,$env:BLOOD_NO_VERDICT_CACHE = $old
}
