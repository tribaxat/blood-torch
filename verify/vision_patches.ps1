#Requires -Version 7.4
# Build a consumer package outside the library that projects the reference
# 64 by 64 scene into 64 patch embeddings, require its reproducible values in
# two processes, accept a valid layer and refuse each unsupported size and
# image shape with its specific typed error and the parameters unchanged.
# The contract is in docs/patch-embedding.md. No GPU, Python or decoder is needed.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = New-Item -ItemType Directory -Path "$root/runs/vision-patches-$([guid]::NewGuid().ToString('n'))"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
Copy-Item "$PSScriptRoot/vision_patches.blood.txt" "$dir/app/main.blood"
'Package { name: "patches_demo", entry: "patches_demo.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" } }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii

# Pinned from the first run of this protocol (the first scene of
# paired_scenes at PAIRED_VERSION 1). The output digest covers exact copies of
# pixels, so it does not depend on float rounding. A changed value means the
# patch order, the scene or the hash changed.
$fixture = @'
scene digest 312767983229340391
patches 64 values 192
output digest 1680418241789845559
pixel gradients of a sum all 1: 12288
trainable 13376 workspace elements 61440 bytes 245760
'@.Trim() -replace "`r",''
# Each case changes one thing in a valid base. The refusal must name it and the
# report must not say CHANGED.
$cases = [ordered]@{
    'patch-zero' = 'PatchError.Patch { patch: 0 }'
    'zero-width' = 'PatchError.Size { width: 0, height: 8 }'
    'wide' = 'PatchError.Size { width: 257, height: 8 }'
    'huge-width' = 'PatchError.Size { width: 18446744073709551615, height: 8 }'
    'grid' = 'PatchError.Grid { width: 10, height: 8, patch: 4 }'
    'patch-huge' = 'PatchError.Grid { width: 8, height: 8, patch: 18446744073709551615 }'
    'outputs-zero' = 'PatchError.Outputs { outputs: 0 }'
    'outputs-big' = 'PatchError.Outputs { outputs: 16385 }'
    'outputs-max' = 'PatchError.Outputs { outputs: 18446744073709551615 }'
    'oversized' = 'PatchError.Oversized'
    'workspace' = 'PatchError.Workspace'
    'name-taken' = 'PatchError.Param { error: ParamError.DuplicateName { id: ParamId { at: 1 } } }'
    'wrong-rank' = 'TapeError.Tensor { error: TensorError.Rank { rank: 2 } }'
    'wrong-channels' = 'TapeError.Tensor { error: TensorError.Length { expected: 3, actual: 1 } }'
    'wrong-height' = 'TapeError.Tensor { error: TensorError.Length { expected: 4, actual: 8 } }'
    'wrong-width' = 'TapeError.Tensor { error: TensorError.Length { expected: 8, actual: 4 } }'
}
$controls = [ordered]@{
    'control' = 'accepted entries 4 trainable 265'
    'shape-control' = 'accepted nodes \d+'
}
$passed = $false
Push-Location $dir
try {
    # The Python launcher is installed in WINDIR itself, so leave that out.
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    if (Get-Command python,python3,py -ErrorAction SilentlyContinue) { throw 'Python is on the restricted path' }
    blood build patches_demo.main --release -o patches.exe
    if ($LASTEXITCODE) { throw 'Build failed' }
    foreach ($run in 1,2) {
        $out = (./patches.exe fixture 2>&1 | Out-String).Trim() -replace "`r",''
        if ($LASTEXITCODE) { throw "Fixture run $run failed: $out" }
        if ($out -ne $fixture) { throw "Fixture run $run differs from the pinned values:`n$out`nexpected:`n$fixture" }
    }
    Write-Output $fixture
    Write-Output 'fixture values match the pinned values in two processes'
    foreach ($name in $controls.Keys) {
        $out = (./patches.exe refuse $name 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -or $out -notmatch "^$($controls[$name])`$") { throw "Valid control $name not accepted as expected (exit $LASTEXITCODE): $out" }
        Write-Output "accepted as expected: $name ($out)"
    }
    foreach ($name in $cases.Keys) {
        $out = (./patches.exe refuse $name 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -eq 0) { throw "Process accepted ${name}: $out" }
        if ($out -match 'trap|CHANGED') { throw "Process trapped or changed state on ${name}: $out" }
        $want = ($cases[$name] -replace '([{}.])','\$1')
        if ($out -notmatch "(?m)^refused $want\r?`$" -or $out -match '(?m)^accepted') { throw "Wrong refusal for ${name}: $out" }
        Write-Output "refused as expected: $name ($($cases[$name] -replace '(Patch|Tape|Param)Error\.',''))"
    }
    # An unknown case is a usage error, never a silent acceptance.
    $out = (./patches.exe refuse bogus 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -eq 0 -or $out -match '(?m)^accepted' -or $out -notmatch 'patches_demo.Outcome') { throw "Unknown case not refused cleanly: $out" }
    Write-Output "refused as expected: unknown case"
    $passed = $true
}
finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
    # Keep a failed run's folder for inspection.
    if ($passed) { Remove-Item -LiteralPath $dir.FullName -Recurse -Force }
}
# A refused input exits nonzero, which the CI shell would report.
exit 0
