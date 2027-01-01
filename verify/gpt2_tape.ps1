#Requires -Version 7.4
# A frozen GPT-2 on the tape (gpt2_tape.blood), forward and backward on the CPU at the contexts 128 and 1024, with a
# low-rank adapter on every qkv projection as the only trainable entries. By default GPT-2 small: 12 layers, 768
# channels, 50257 tokens, about 124M parameters, with generated weights (no model file, no network, no Python).
# Three parts, in two runs of the program (modes plain and stress):
# 1. GPT-2-scale weights (Gpt2Tape.init_flat as it is: gains 1, biases 0). Up to 128 positions the logits and the loss are
#    compared with the frozen CPU forward (GPT.forward): the loss under 1e-5, the logits under 2e-5 absolute, the bound of
#    the unit tests and of imports. This is criterion 1 of #141 and the bound is never widened. At 1024 positions the program
#    checks that the loss and every adapter gradient are finite and that every adapter entry gets a gradient.
#    A control with nonzero biases (up to 0.02) and gains not all 1 (up to 0.05 away) holds the same 2e-5 at 128 positions
#    and must move the logits by more than 10 times that bound, so the realistic fixture still exercises both.
# 2. The stress case, recorded: the same weights with a periodic offset of up to 0.02 on every entry, which drives the residual
#    stream to hundreds, where one FP32 step is 1e-5 to 1e-4. Here an absolute 2e-5 cannot hold for any FP32 forward. Both the tape
#    forward and the frozen forward must stay within a bound of a float64 reference forward of the same weights, derived below.
# Not run in CI (the full model peaks near 4 GB). Run it alone: the seconds are not a measurement. -Small uses 2 layers, 128 channels and 300 tokens
# to check the script itself. Writes raw output, hashes and metadata to a new folder in runs/.
# Derivation of the stress bound (written before the first run of this check; when it fails, report it, never widen it).
#   e = 2^-23, the FP32 machine epsilon (one unit in the last place of a value in [1,2)); L layers of width W.
#   S = the largest absolute value of the final residual stream of the float64 reference (measured).
#   sigma = the smallest row standard deviation of that stream (measured); R = the largest 2-norm of a token embedding row, which is
#   the head (measured); G = 1.02, the largest norm gain (1 plus the offset of the fixture, at most 5*0.004 = 0.02).
#   Model: each of the 2L residual additions rounds the stream by at most e*S/2. The roundings inside a block (projections, attention,
#   GELU) are allowed the same again, so each addition carries at most e*S. The error of any stream element is at most 2L*e*S.
#   The final layer norm divides by the row standard deviation (at least sigma) and multiplies by a gain (at most G), so an element of
#   its output is off by at most 2L*e*S*G/sigma and the output row by at most sqrt(W) times that in the 2-norm. A logit is that row
#   times a token embedding row, so by Cauchy-Schwarz it is off by at most
#       B = 2L * e * S * G * sqrt(W) * R / sigma.
#   Both f32 forwards must be within B of the float64 logits. The difference between the two forwards is not bounded separately: it is at
#   most 2B by the triangle inequality, and it is recorded. The rounding of the head product itself is not in the model.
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
    bounds = 'up to 128 positions: loss 1e-5 absolute, logits 2e-5 absolute (as the unit tests); stress case: the bound B of the derivation at the top of the script, against float64'
}
Push-Location $dir
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    blood build gpt2_tape_check.main --release -o gpt2.exe | Out-Null
    if ($LASTEXITCODE) { throw 'Build failed' }
    $lines = @(./gpt2.exe @shape plain)
    if ($LASTEXITCODE) { throw "Program exited with $LASTEXITCODE" }
    $stress = @(./gpt2.exe @shape stress)
    if ($LASTEXITCODE) { throw "Stress run exited with $LASTEXITCODE" }
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
}
$lines | Set-Content "$dir/raw.txt"
$stress | Set-Content "$dir/stress.txt"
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
# The bound is the one of the unit tests and of imports, 2e-5 absolute. It is not loosened (criterion 1 of #141).
if (-not ($checks['128,logits_max_diff'] -le 2e-5)) { throw "Logits differ from the frozen forward by $($checks['128,logits_max_diff']) (bound 2e-5), the largest logit is $($checks['128,logits_max_abs'])" }
if (-not ($checks['128,loss_diff'] -le 1e-5)) { throw "Loss differs from the frozen forward by $($checks['128,loss_diff'])" }
$control = @{}
foreach ($l in $lines | Where-Object { $_ -like 'control,*' }) {
    $f = $l -split ','
    if ($f.Count -ne 3) { throw "Bad control line: $l" }
    $control[$f[1]] = [double]::Parse($f[2],$inv)
}
if ($control.Count -ne 5) { throw "Expected five control values, got $($control.Count)" }
if (-not ($control['biases_nonzero'] -gt 0)) { throw 'Control: no nonzero bias' }
if (-not ($control['gains_not_one'] -gt 0)) { throw 'Control: every gain is 1' }
if (-not ($control['logits_shift'] -gt 10*2e-5)) { throw "Control: the biases and gains move the logits by only $($control['logits_shift'])" }
if (-not ($control['logits_max_diff'] -le 2e-5)) { throw "Control: logits differ from the frozen forward by $($control['logits_max_diff']) (bound 2e-5)" }
if (-not ($control['loss_diff'] -le 1e-5)) { throw "Control: loss differs from the frozen forward by $($control['loss_diff'])" }
$st = @{}
foreach ($l in $stress | Where-Object { $_ -like 'stress,*' }) {
    $f = $l -split ','
    if ($f.Count -ne 3) { throw "Bad stress line: $l" }
    $st[$f[1]] = [double]::Parse($f[2],$inv)
}
if ($st.Count -ne 6) { throw "Expected six stress values, got $($st.Count)" }
$eps = [math]::Pow(2,-23)
$bound = 2*$layers*$eps*$st['stream_max']*1.02*[math]::Sqrt([double]$shape[1])*$st['wte_norm_max']/$st['sigma_min']
$meta.stress_bound = $bound
Write-Host "Stress bound B = $bound (stream $($st['stream_max']), sigma $($st['sigma_min']), embedding norm $($st['wte_norm_max']))"
if (-not ($st['tape_vs_f64'] -le $bound)) { throw "Stress: the tape differs from float64 by $($st['tape_vs_f64']), bound $bound" }
if (-not ($st['frozen_vs_f64'] -le $bound)) { throw "Stress: the frozen forward differs from float64 by $($st['frozen_vs_f64']), bound $bound" }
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
[ordered]@{ meta = $meta; output = $lines; stress = $stress } | ConvertTo-Json -Depth 4 | Set-Content "$dir/results.json"
$lines + $stress | ForEach-Object { Write-Host $_ }
Write-Host 'GPT-2 on the tape passed: logits and loss agree with the frozen forward under 2e-5, the stress case stays within its float64 bound, adapter gradients finite at 128 and 1024 positions'
