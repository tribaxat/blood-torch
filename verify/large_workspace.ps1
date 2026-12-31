#Requires -Version 7.4
# Planner boundary tests on the CPU. With -Gpu: load, capture and replay one 20 GiB
# workspace on the GPU and compare its gradient norm with FP64. Run the GPU part alone.
param([switch]$Gpu, [int]$Gib = 20, [long]$Count = 1280000000, [double]$Bound = 0.0001)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/large-workspace-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"

# The planner tests run in build.ps1 as well. Here each named test must execute once and pass.
. "$root/scripts/windows.ps1"
$old = $env:Path, $env:BLOOD_CC, $env:LIB, $env:BLOOD_NO_VERDICT_CACHE
$text = ''
try {
    $env:Path = "$root\.tools\llvm\bin;$env:Path"
    $env:BLOOD_CC = "$root\.tools\llvm\bin\clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    $env:BLOOD_NO_VERDICT_CACHE = '1'
    Push-Location $root
    foreach ($name in 'plan accepts 2^32-65536 logit elements and refuses 2^32',
        'plan sizes workspaces above 2^32 bytes without wrapping',
        'device budget admits a plan at its exact size',
        'CUDA plans straddling 2^32 workspace bytes','plan accepts the largest attention scores') {
        $one = & "$root/.tools/bin/blood.exe" test -k $name 2>&1 | Out-String
        $code = $LASTEXITCODE
        $text += $one
        if ($code -or $one -notmatch 'executed=1 passed=1 failed=0') { throw "Planner test failed or did not run: $name" }
    }
    Pop-Location
} finally { $env:Path, $env:BLOOD_CC, $env:LIB, $env:BLOOD_NO_VERDICT_CACHE = $old }
Set-Content "$dir/planner-tests.txt" $text
Write-Host 'planner tests: 5 executed, 5 passed'
if (!$Gpu) { return }

& pwsh -NoProfile -File "$root/gpu/build.ps1"
if ($LASTEXITCODE) { throw 'GPU build failed' }
$smi = nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
if ($LASTEXITCODE) { throw 'Missing GPU' }
Set-Content "$dir/gpu.txt" $smi
Write-Host "gpu: $smi"
$out = & pwsh -NoProfile -File "$root/gpu/run.ps1" workspace $Gib $Count 2>&1 | Out-String
$ok = $LASTEXITCODE
Set-Content "$dir/workspace.txt" $out
Write-Host $out
if ($ok) { throw "Workspace run failed ($ok)" }
if ($out -notmatch 'workspace_ok' -or $out -notmatch "workspace_bytes=$([long]$Gib*1073741824) " -or
    $out -notmatch 'driver_api=\d+' -or $out -notmatch 'loaded_and_captured') { throw 'Incomplete workspace report' }
if ($out -notmatch 'norm_relative_error=([0-9.e+-]+)' -or [double]::Parse($Matches[1],[Globalization.CultureInfo]::InvariantCulture) -gt $Bound) {
    throw "Norm error above $Bound"
}
$probes = ([regex]::Matches($out,'moment_relative_error=0')).Count
if ($probes -lt 4) { throw 'Missing moment probes' }

# Counterexamples: each is refused with a nonzero exit and no success line.
$n = 0
foreach ($case in @(@(23,1280000000), @(20,1342177281), @(1,1000000000), @(0,10))) {
    $n++
    $refused = & pwsh -NoProfile -File "$root/gpu/run.ps1" workspace $case[0] $case[1] 2>&1 | Out-String
    $refusedCode = $LASTEXITCODE
    Set-Content "$dir/refused-$n.txt" "args=$($case -join ' ') exit=$refusedCode`n$refused"
    if (!$refusedCode -or $refused -match 'workspace_ok') { throw "Accepted workspace $($case -join ' ')" }
}
Write-Host 'large workspace ok'
