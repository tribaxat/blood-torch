#Requires -Version 7.4
# Build a consumer package outside the library that generates the paired scene
# fixture, require its reproducible hashes in two processes, accept a valid
# example and refuse each invalid input with its specific typed error.
# The contract is in docs/paired-inputs.md. No GPU, Python or decoder is needed.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = New-Item -ItemType Directory -Path "$root/runs/vision-inputs-$([guid]::NewGuid().ToString('n'))"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
Copy-Item "$PSScriptRoot/vision_inputs.blood.txt" "$dir/app/main.blood"
'Package { name: "vision_demo", entry: "vision_demo.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" } }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii

# Pinned from the first run of this protocol (PAIRED_VERSION 1, 48 scenes,
# salt 1). A changed value means the fixture, the preprocessing or the hash
# changed, which needs a new PAIRED_VERSION and a documented reason.
$fixture = @'
examples 192 digest 7469709063597060430
first identity 9509729423623110540 digest 312767983229340391
train examples 156 digest 3720285160001718171
validation examples 28 digest 1689097575968579940
test examples 8 digest 14973882441471197345
partitions disjoint
'@.Trim() -replace "`r",''
$control = 'accepted identity 7988503116420673956 digest 4587061320808574113'
# Each case changes one thing in a valid base. The refusal must name it.
$cases = [ordered]@{
    'nan' = 'PairedError.Nonfinite { at: 5 }'
    'infinity' = 'PairedError.Nonfinite { at: 7 }'
    'above-one' = 'PairedError.Range { at: 0 }'
    'below-zero' = 'PairedError.Range { at: 11 }'
    'short-pixels' = 'PairedError.Pixels { expected: 12, actual: 11 }'
    'long-pixels' = 'PairedError.Pixels { expected: 12, actual: 13 }'
    'zero-width' = 'PairedError.Size { width: 0, height: 2 }'
    'wide' = 'PairedError.Size { width: 257, height: 2 }'
    'tall' = 'PairedError.Size { width: 2, height: 257 }'
    'huge' = 'PairedError.Size { width: 18446744073709551615, height: 2 }'
    'empty-text' = 'PairedError.Text { len: 0 }'
    'long-text' = 'PairedError.Text { len: 1536 }'
    'mask-short' = 'PairedError.MaskLength { expected: 4, actual: 3 }'
    'mask-value' = 'PairedError.MaskValue { at: 2 }'
    'mask-empty' = 'PairedError.MaskTarget'
    'mask-first' = 'PairedError.MaskTarget'
    'same-scene' = 'PairedError.DuplicateScene { scene: \d+ }'
    'same-composition' = 'PairedError.DuplicateComposition { composition: \d+ }'
}
$passed = $false
Push-Location $dir
try {
    # The Python launcher is installed in WINDIR itself, so leave that out.
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    if (Get-Command python,python3,py -ErrorAction SilentlyContinue) { throw 'Python is on the restricted path' }
    blood build vision_demo.main --release -o vision.exe
    if ($LASTEXITCODE) { throw 'Build failed' }
    foreach ($run in 1,2) {
        $out = (./vision.exe fixture 2>&1 | Out-String).Trim() -replace "`r",''
        if ($LASTEXITCODE) { throw "Fixture run $run failed: $out" }
        if ($out -ne $fixture) { throw "Fixture run $run differs from the pinned hashes:`n$out`nexpected:`n$fixture" }
    }
    Write-Output $fixture
    Write-Output 'fixture hashes match the pinned values in two processes'
    $out = (./vision.exe refuse control 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -or $out -ne $control) { throw "Valid control not accepted as expected (exit $LASTEXITCODE): $out" }
    Write-Output "accepted as expected: control ($($control -replace '^accepted '))"
    foreach ($name in $cases.Keys) {
        $out = (./vision.exe refuse $name 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -eq 0) { throw "Process accepted ${name}: $out" }
        if ($out -match 'trap') { throw "Process trapped on ${name}: $out" }
        $want = ($cases[$name] -replace '([{}.])','\$1')
        if ($out -notmatch "(?m)^refused $want\r?`$" -or $out -match '(?m)^accepted') { throw "Wrong refusal for ${name}: $out" }
        Write-Output "refused as expected: $name ($($cases[$name] -replace 'PairedError\.',''))"
    }
    # An unknown case is a usage error, never a silent acceptance.
    $out = (./vision.exe refuse bogus 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -eq 0 -or $out -match '(?m)^accepted' -or $out -notmatch 'vision_demo.Outcome') { throw "Unknown case not refused cleanly: $out" }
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
