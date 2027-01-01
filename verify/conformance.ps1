#Requires -Version 7.4
# Runs the backend conformance suite (docs/conformance.md).
# Default: the CPU harness tests of conformance_tests.blood. Each must run and pass. Needs no worker or GPU and runs in CI.
# -Gpu: also builds verify/conformance-cuda.blood.txt against the staged library and runs it on the local
# GPU. The fixture compares the CUDA trainer with the CPU reference quantity by quantity and prints one
# measure line for each, with its tolerance. Run the -Gpu part alone, with the gpu lock held.
# Results of the -Gpu part go to a new folder in runs/. Measures no time. The fixture runs FP32, BF16 and FP16.
param(
    [switch]$Gpu,
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" })
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
$expectedTests = 18
# Lines without a dtype are FP32 and also hold the refusals, views and cleanup. A BF16 or FP16 line has the dtype after the
# word measure or case (lower case: a case of the FP32 part can start with FP16 or BF16 in capitals). Measures are the same
# set for each dtype. Cases per dtype, counted from the fixture: 9 outside the six update comparisons (3 next ids, another
# answer, a changed id, the mask value 0.5, the two weight scales, a file that exists, the reloaded step) and 6 in each
# comparison (step counters, a reference without row 3, stale weights, a reference gradient of twice the size, no decay, half
# the rate): 9 + 6*6 = 45. FP32 has 5 per comparison (no twice control) and 11 more for refusals, views and cleanup: 9 + 30 + 11 = 50.
$expectedMeasures = 63
$expectedCases = 50
$mixedMeasures = 63
$mixedCases = @{ bf16 = 45; fp16 = 45 }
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
        $listed = @(& "$root/.tools/bin/blood.exe" test --list 2>&1 | Where-Object { "$_" -match 'conformance ' })
        if ($listed.Count -ne $expectedTests) { throw "Expected $expectedTests conformance tests, found $($listed.Count)" }
        $out = @(& "$root/.tools/bin/blood.exe" test -k 'conformance ' 2>&1)
        $code = $LASTEXITCODE
        $out | ForEach-Object { Write-Host $_ }
        $line = @($out | Where-Object { "$_" -match 'executed=\d+ passed=\d+ failed=\d+' })
        if ($code -ne 0 -or $line.Count -ne 1 -or "$($line[0])" -notmatch "executed=$expectedTests passed=$expectedTests failed=0 ") {
            throw "CPU conformance tests failed or did not all run (exit $code)"
        }
    } finally { Pop-Location }
    if (!$Gpu) { Write-Host "conformance CPU tests=$expectedTests passed"; return }

    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (!$smi) { throw 'No NVIDIA driver found (nvidia-smi is missing). -Gpu needs a CUDA GPU and cannot run in CI.' }
    $found = Resolve-Path -LiteralPath $Cuda -ErrorAction SilentlyContinue
    if (!$found -or !(Test-Path -LiteralPath "$($found.Path)/bin/x86_64/cublas64_13.dll")) { throw "CUDA 13 toolkit not found at '$Cuda' (cublas64_13.dll missing). Set BLOODTORCH_CUDA or pass -Cuda." }
    $cudaRoot = $found.Path
    $dir = (New-Item -ItemType Directory -Path "$root/runs/conformance-$([guid]::NewGuid().ToString('n'))").FullName
    Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
    New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
    Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -notin 'workspace.blood','package.blood','checks.blood' -and $_.Name -notlike '*_tests.blood' } | Copy-Item -Destination "$dir/lib"
    Get-ChildItem "$root/gpu/*.blood" -File | Where-Object { $_.Name -notin 'main.blood','package.blood' } | Copy-Item -Destination "$dir/lib"
    Get-Content "$root/gpu/package.blood" | Where-Object { $_ -notmatch 'entry:' } | Set-Content "$dir/lib/package.blood" -Encoding ascii
    'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
    'Package { name: "cuda_conformance", entry: "cuda_conformance.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [.Scheduler], allow_ffi: true }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
    Copy-Item "$PSScriptRoot/conformance-cuda.blood.txt" "$dir/app/main.blood"
    $env:Path = "$cudaRoot/bin/x86_64;$cudaRoot/bin;$env:Path"
    $env:LIB = "$dir;$cudaRoot\lib\x64;$env:LIB"
    Push-Location $dir
    try {
        @('LIBRARY cublas64_13.dll','EXPORTS','cublasCreate_v2','cublasDestroy_v2','cublasSetStream_v2','cublasSgemm_v2','cublasSgemmStridedBatched') | Set-Content cublas.def -Encoding ascii
        & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:cublas.def /out:cublas.lib | Out-Null
        & "$root/.tools/bin/blood.exe" check | Out-Null
        if ($LASTEXITCODE) { throw 'CUDA conformance fixture check failed' }
        & "$root/.tools/bin/blood.exe" build cuda_conformance.main --release -o check.exe | Out-Null
        if ($LASTEXITCODE) { throw 'CUDA conformance fixture build failed' }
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
        program_sha256 = (Get-FileHash "$PSScriptRoot/conformance-cuda.blood.txt").Hash
        harness_sha256 = (Get-FileHash "$root/conformance.blood").Hash
    } | ConvertTo-Json | Set-Content "$dir/results.json"
    $measures = @($lines | Where-Object { "$_" -match '^measure ' })
    $cases = @($lines | Where-Object { "$_" -match '^case ' })
    $perDtype = [ordered]@{}
    foreach ($d in 'bf16','fp16') {
        $perDtype[$d] = [ordered]@{
            measures = @($measures | Where-Object { "$_" -cmatch "^measure $d " }).Count
            cases = @($cases | Where-Object { "$_" -cmatch "^case $d " }).Count
            failed = @($measures + $cases | Where-Object { "$_" -cmatch "^(measure|case) $d " -and "$_" -notmatch ' pass$' }).Count
        }
    }
    $perDtype['fp32'] = [ordered]@{
        measures = @($measures | Where-Object { "$_" -cnotmatch '^measure (bf16|fp16) ' }).Count
        cases = @($cases | Where-Object { "$_" -cnotmatch '^case (bf16|fp16) ' }).Count
        failed = @($measures + $cases | Where-Object { "$_" -cnotmatch '^(measure|case) (bf16|fp16) ' -and "$_" -notmatch ' pass$' }).Count
    }
    $perDtype | ConvertTo-Json -Depth 3 | Set-Content "$dir/per_dtype.json"
    foreach ($d in $perDtype.Keys) { Write-Host "  $d measures=$($perDtype[$d].measures) cases=$($perDtype[$d].cases) failed=$($perDtype[$d].failed)" }
    $failed = @($measures + $cases | Where-Object { "$_" -notmatch ' pass$' })
    $failed | ForEach-Object { Write-Host $_ }
    $summary = @($lines -match '^summary ')
    Write-Host "cuda conformance measures=$($measures.Count) cases=$($cases.Count) failed=$($failed.Count)"
    $countsOk = $perDtype['fp32'].measures -eq $expectedMeasures -and $perDtype['fp32'].cases -eq $expectedCases -and
        $perDtype['bf16'].measures -eq $mixedMeasures -and $perDtype['fp16'].measures -eq $mixedMeasures -and
        $perDtype['bf16'].cases -eq $mixedCases['bf16'] -and $perDtype['fp16'].cases -eq $mixedCases['fp16']
    if ($code -ne 0 -or $failed.Count -or !$countsOk -or $summary.Count -ne 1 -or
        $summary[0] -ne "summary measures=$($measures.Count) cases=$($cases.Count) failed=0") {
        throw "CUDA conformance check failed (exit $code)"
    }
} finally {
    $env:Path,$env:LIB,$env:BLOOD_CC,$env:BLOOD_NO_VERDICT_CACHE = $old
}
