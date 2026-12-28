#Requires -Version 7.4
# Build the custom layer example (docs/extending.md) in a fresh folder outside the library, with public
# functions only, and check its output. Positive: the gradient check passes, a few steps train, the CPU
# declaration refuses CUDA and a rule that returns a gradient of the wrong shape is refused without
# writing a gradient. Negative: two whole processes must end in the typed refusals, without a trap.
# It measures no time. Not run in CI.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = New-Item -ItemType Directory -Path "$root/runs/custom-layer-$([guid]::NewGuid().ToString('n'))"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
Copy-Item "$root/examples/custom-layer/main.blood" "$dir/app"
(Get-Content "$root/examples/custom-layer/package.blood" -Raw).Replace('"../.."','"../lib"') | Set-Content "$dir/app/package.blood" -Encoding ascii
Push-Location $dir
try {
    # The Python launcher is installed in WINDIR itself, so leave that out.
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    if (Get-Command python,python3,py -ErrorAction SilentlyContinue) { throw 'Python is on the restricted path' }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    blood build custom_layer_demo.main --release -o custom-layer.exe
    if ($LASTEXITCODE) { throw 'Build failed' }
    Write-Output "built in $([int]$clock.Elapsed.TotalSeconds) s"

    $out = (./custom-layer.exe 2>&1 | Out-String).Trim()
    $code = $LASTEXITCODE
    Write-Output $out
    if ($code) { throw "The example failed (exit $code)" }
    if ($out -notmatch '(?m)^gradcheck checked 26 failures 0\r?$') { throw 'The gradient check did not pass on all 26 elements' }
    if ($out -notmatch '(?m)^loss first \S+ last \S+ scale \S+\r?$') { throw 'No training line' }
    if ($out -notmatch '(?m)^devices cpu true cuda false\r?$') { throw 'The declaration is not CPU only' }
    if ($out -notmatch '(?m)^refused cuda: TapeError\.Unsupported \{ device: DeviceKind\.Cuda \}\r?$') { throw 'CUDA was not refused with TapeError.Unsupported' }
    if ($out -notmatch '(?m)^refused wrong shape: TapeError\.CustomShape \{ input: 1 \} gradients unchanged true\r?$') { throw 'The wrong shape was not refused with unchanged gradients' }
    if ($out -notmatch '(?m)^accepted right shape: accepted gradients unchanged false\r?$') { throw 'The right shape was not accepted' }

    # Whole-process refusals: a nonzero exit, a typed failure (the variant is shown by the lines above) and no trap.
    foreach ($case in @(@('cuda','TapeError'),@('broken','TapeError'))) {
        $o = (./custom-layer.exe $case[0] 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -eq 0) { throw "Process accepted $($case[0]): $o" }
        if ($o -match 'trap' -or $o -notmatch "blood failure: .*$($case[1])") { throw "Not a typed refusal for $($case[0]): $o" }
        Write-Output "refused as expected: $($case[0])"
    }
    $o = (./custom-layer.exe nonsense 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -eq 0 -or $o -match 'trap') { throw "Unknown mode not refused cleanly: $o" }
    Write-Output "total $([int]$clock.Elapsed.TotalSeconds) s"
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
}
# The refused runs above leave a nonzero exit code, which the CI shell would report.
exit 0
