#Requires -Version 7.4
# A frozen GPT-2 on the tape (gpt2_tape.blood), forward and backward on the CPU at the contexts 128 and 1024, with a
# low-rank adapter on every qkv projection as the only trainable entries. By default GPT-2 small: 12 layers, 768
# channels, 50257 tokens, about 124M parameters, with generated weights (no model file, no network, no Python).
# Up to 128 positions the logits and the loss are compared with the frozen CPU forward (GPT.forward): the loss under
# the bound of the unit tests (1e-5), the logits under 1e-4 of the largest logit, see below. At 1024 positions the program checks that the loss
# and every adapter gradient are finite and that every adapter entry gets a gradient.
# Not run in CI (the full model peaks near 4 GB). Run it alone: the seconds are not a measurement. -Small uses 2 layers, 128 channels and 300 tokens
# to check the script itself. Writes raw output, hashes and metadata to a new folder in runs/.
param([switch]$Small)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = (New-Item -ItemType Directory -Path "$root/runs/gpt2-tape-$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
'Package { name: "gpt2_tape_check", entry: "gpt2_tape_check.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [] }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
Copy-Item "$PSScriptRoot/gpt2_tape.blood.txt" "$dir/app/main.blood"
$shape = if ($Small) { @('2','128','300') } else { @('12','768','50257') }
$meta = [ordered]@{
    revision = git -C $root rev-parse HEAD
    dirty = [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
    blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
    shape = $shape -join 'x'
    program_sha256 = (Get-FileHash "$PSScriptRoot/gpt2_tape.blood.txt").Hash
    model_sha256 = (Get-FileHash "$root/gpt2_tape.blood").Hash
    bounds = 'up to 128 positions: loss 1e-5 absolute, logits 1e-4 of the largest logit (the unit tests use 2e-5 absolute on a tiny model)'
}
Push-Location $dir
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    blood build gpt2_tape_check.main --release -o gpt2.exe | Out-Null
    if ($LASTEXITCODE) { throw 'Build failed' }
    $lines = @(./gpt2.exe @shape)
    if ($LASTEXITCODE) { throw "Program exited with $LASTEXITCODE" }
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
}
$lines | Set-Content "$dir/raw.txt"
$model = @($lines | Where-Object { $_ -like 'model,*' })
if ($model.Count -ne 1) { throw "Expected one model line, got $($model.Count): $($lines -join '; ')" }
$layers = [int]$shape[0]
$inv = [Globalization.CultureInfo]::InvariantCulture
$checks = @{}
foreach ($l in $lines | Where-Object { $_ -like 'check,*' }) {
    $f = $l -split ','
    if ($f.Count -ne 4) { throw "Bad check line: $l" }
    $checks["$($f[1]),$($f[2])"] = [double]::Parse($f[3],$inv)
}
if ($checks.Count -ne 4) { throw "Expected four checks at context 128, got $($checks.Count)" }
# The unit tests bound the logits of a tiny model by 2e-5 absolute. Rounding grows with width, depth and the size of the
# logits, so this model is held to 1e-4 of its largest logit, from the stage-count argument at the top of gpt_tape_tests.blood
# (about 70 stages of dot products of up to 3072 terms). The first run of this script used 2e-5 and failed at 1.3e-4 for logits up to 8.5.
if (-not ($checks['128,logits_max_diff'] -le 1e-4*$checks['128,logits_max_abs'])) { throw "Logits differ from the frozen forward by $($checks['128,logits_max_diff']), the largest logit is $($checks['128,logits_max_abs'])" }
if (-not ($checks['128,loss_diff'] -le 1e-5)) { throw "Loss differs from the frozen forward by $($checks['128,loss_diff'])" }
$results = @($lines | Where-Object { $_ -like 'result,*' })
if ($results.Count -ne 2) { throw "Expected results at two contexts, got $($results.Count)" }
$seen = @()
foreach ($l in $results) {
    $f = $l -split ','
    if ($f.Count -ne 8) { throw "Bad result line: $l" }
    $loss = [double]::Parse($f[2],$inv); $norm = [double]::Parse($f[3],$inv)
    $seen += $f[1]
    if (-not [double]::IsFinite($loss) -or $loss -le 0) { throw "Loss at context $($f[1]) is $loss" }
    if (-not [double]::IsFinite($norm) -or $norm -le 0) { throw "Gradient norm at context $($f[1]) is $norm" }
    if ([int]$f[4] -ne 2*$layers) { throw "Context $($f[1]): $($f[4]) of $(2*$layers) adapter entries have a gradient" }
    if ([int]$f[5] -ne 0) { throw "Context $($f[1]): $($f[5]) non-finite gradient values" }
}
if (($seen -join ',') -ne '128,1024') { throw "Contexts $($seen -join ',')" }
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
[ordered]@{ meta = $meta; output = $lines } | ConvertTo-Json -Depth 4 | Set-Content "$dir/results.json"
$lines | ForEach-Object { Write-Host $_ }
Write-Host 'GPT-2 on the tape passed: logits and loss agree with the frozen forward, adapter gradients finite at 128 and 1024 positions'
