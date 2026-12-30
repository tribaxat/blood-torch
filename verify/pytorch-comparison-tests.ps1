#Requires -Version 7.4
# Run after a local -Smoke. Test copies only, leaving the original run intact.
param(
    [Parameter(Mandatory)][string]$Run,
    [string]$ReferencePython = "$PSScriptRoot\..\.tools\torch-reference\Scripts\python.exe"
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. "$PSScriptRoot/pytorch-comparison-plan.ps1"
foreach ($limit in 25,40) {
    if (!(Test-ComparisonLoad @(0,1,2,($limit-1)) $limit) -or
        (Test-ComparisonLoad @(0,1,2,$limit) $limit) -or
        (Test-ComparisonLoad @(0,1,2,'missing') $limit) -or
        (Test-ComparisonLoad @(0,1,2) $limit)) { throw "Incorrect guard at $limit" }
}
$root = Split-Path $PSScriptRoot
$dir = (Resolve-Path -LiteralPath $Run).Path
$meta = (Get-Content "$dir/environment.json" -Raw | ConvertFrom-Json).meta
if (!$meta.smoke -or $meta.protocol_version -ne 4 -or !(Test-Path "$dir/NOT-FOR-PUBLICATION.txt")) {
    throw 'Provide a local protocol 4 smoke run with fixtures and the built Blood program'
}
$work = (New-Item -ItemType Directory -Path "$root/runs/comparison-tests-$([guid]::NewGuid())").FullName
Write-Host "Smoke checks in runs/$(Split-Path $work -Leaf)"
$files = 'windows.csv','checks.csv','unavailable.csv','gpu-activity.csv','info.csv','environment.json','NOT-FOR-PUBLICATION.txt'
foreach ($file in $files) { Copy-Item -LiteralPath "$dir/$file" -Destination $work }
$checks = @(Import-Csv "$work/checks.csv")
$windows = @(Import-Csv "$work/windows.csv")
$missing = @(Import-Csv "$work/unavailable.csv")
$activity = @(Import-Csv "$work/gpu-activity.csv")
$info = @(Import-Csv "$work/info.csv")
Assert-ComparisonPlan $meta $checks $missing $windows $activity $info
& pwsh -NoProfile -File "$PSScriptRoot/pytorch-comparison-report.ps1" -Run $work *> "$work/control.log"
if ($LASTEXITCODE -or !(Select-String -Path "$work/report.md" -SimpleMatch 'SMOKE RUN') -or
    @(Import-Csv "$work/report.csv").Count -ne $(if ($meta.cuda) { 160 } else { 144 })) { throw 'Smoke report control failed' }

function Test-PlanRefusal($Name, $Expected, $BadChecks, $BadWindows, $BadActivity, $BadInfo=$info, $BadMeta=$meta) {
    $copy = (New-Item -ItemType Directory -Path "$work/$Name").FullName
    foreach ($file in 'unavailable.csv','NOT-FOR-PUBLICATION.txt') {
        Copy-Item -LiteralPath "$work/$file" -Destination $copy
    }
    [ordered]@{meta=$BadMeta} | ConvertTo-Json -Depth 8 | Set-Content "$copy/environment.json"
    $BadInfo | Export-Csv "$copy/info.csv" -NoTypeInformation
    $BadChecks | Export-Csv "$copy/checks.csv" -NoTypeInformation
    $BadWindows | Export-Csv "$copy/windows.csv" -NoTypeInformation
    $BadActivity | Export-Csv "$copy/gpu-activity.csv" -NoTypeInformation
    $refusal = $null
    try { Assert-ComparisonPlan $BadMeta $BadChecks $missing $BadWindows $BadActivity $BadInfo }
    catch { $refusal = $_.Exception.Message }
    if ($refusal -notlike "*$Expected*") { throw "Wrong driver refusal for $Name ($refusal)" }
    & pwsh -NoProfile -File "$PSScriptRoot/pytorch-comparison-report.ps1" -Run $copy *> "$copy/rejection.log"
    if ($LASTEXITCODE -ne 1 -or !(Select-String -Path "$copy/rejection.log" -SimpleMatch $Expected) -or
        (Test-Path "$copy/report.csv") -or (Test-Path "$copy/report.md")) { throw "Wrong report refusal for $Name" }
    Write-Host "Driver and report rejected $Name ($refusal)"
}

foreach ($field in 'revision','dirty','finished_utc') {
    $bad = (Get-Content "$work/environment.json" -Raw | ConvertFrom-Json).meta
    $bad.PSObject.Properties.Remove($field)
    $expected = if ($field -eq 'finished_utc') { 'Incomplete comparison run' } else { 'Invalid comparison revision' }
    Test-PlanRefusal $field $expected $checks $windows $activity -BadMeta $bad
}
$measured = (Get-Content "$work/environment.json" -Raw | ConvertFrom-Json).meta
$measured.smoke = $false
$measured.dirty = $false
$measured.rounds = 3
$measured.warmup_windows = 2
$measured.sample_windows = 5
Assert-ComparisonMetadata $measured
$measured.dirty = $true
Test-PlanRefusal dirty-measurement 'Measured run has uncommitted changes' $checks $windows $activity -BadMeta $measured
$bad = @(Import-Csv "$work/info.csv")
$change = $bad | Where-Object { $_.side -eq 'pytorch' -and $_.config -eq 'all' -and $_.name -eq 'threads' } | Select-Object -First 1
$change.value = [int]$change.value+1
Test-PlanRefusal thread-count 'Invalid thread record' $checks $windows $activity -BadInfo $bad
$partial = @($info | Where-Object { !($_.case -eq 'add_row_s' -and $_.name -eq 'workers_parallel' -and $_.round -eq '1') })
Test-PlanRefusal worker-count 'Missing thread record' $checks $windows $activity -BadInfo $partial

$partial = @($windows | Where-Object { !($_.case -eq 'add_row_s' -and $_.variant -eq 'parallel') })
Test-PlanRefusal variant 'Missing planned variant window' $checks $partial $activity
$partial = @($checks | Where-Object { !($_.case -eq 'add_row_s' -and $_.phase -eq 'check' -and $_.what -eq 'parallel_vs_library') })
Test-PlanRefusal check 'Missing planned check' $partial $windows $activity
# Protocol version 4: the composed GPT split into task groups, in threads "all" only.
$partial = @($windows | Where-Object { !($_.case -eq 'gpt_l2w64_r16_c32' -and $_.variant -eq 'composed_groups') })
Test-PlanRefusal groups-variant 'Missing planned variant window' $checks $partial $activity
$partial = @($checks | Where-Object { !($_.case -eq 'gpt_l2w64_r16_c32' -and $_.phase -eq 'check' -and $_.what -eq 'eager_vs_composed_groups.loss0') })
Test-PlanRefusal groups-check 'Missing planned check' $partial $windows $activity
$partial = @($info | Where-Object { !($_.case -eq 'gpt_l2w64_r4_c512' -and $_.name -eq 'threads_composed_groups' -and $_.round -eq '1') })
Test-PlanRefusal groups-count 'Missing thread record' $checks $windows $activity -BadInfo $partial
foreach ($what in 'parallel_vs_library','eager.clipping_active') {
    $bad = @(Import-Csv "$work/checks.csv")
    $change = $bad | Where-Object what -eq $what | Select-Object -First 1
    $change.value = if ($what -eq 'parallel_vs_library') { '1' } else { '0' }
    Test-PlanRefusal $what 'Check contradicts its bound' $bad $windows $activity
}
Test-PlanRefusal duplicate 'duplicate or invalid window' $checks ($windows + $windows[0]) $activity
$bad = @(Import-Csv "$work/checks.csv")
$change = $bad | Where-Object what -eq 'eager_vs_composed.loss0' | Select-Object -First 1
$change.value = '0.01'
$change.bound = '0.1'
Test-PlanRefusal widened 'Check contradicts its bound' $bad $windows $activity
if ($meta.cuda) {
    $partial = @($activity | Where-Object { !($_.case -eq 'cuda_small_mul' -and $_.side -eq 'pytorch') })
    Test-PlanRefusal activity 'Missing GPU activity' $checks $windows $partial
}

# Use the same executable and fixture for both. The only argument change is the worker count.
$exe = "$dir/build-pytorch_cmp/bench.exe"
$arguments = @('check',"$dir/fixtures",$work,'add_row_s','all','smoke')
& $exe @arguments 1 *> "$work/one.log"
if ($LASTEXITCODE -or !(Select-String -Path "$work/one.log" -SimpleMatch 'check,add_row_s,parallel_vs_library,0,0,pass')) {
    throw 'One-worker control failed'
}
& $exe @arguments 0 *> "$work/zero.log"
if ($LASTEXITCODE -ne 1 -or !(Select-String -Path "$work/zero.log" -SimpleMatch 'blood failure: std.Malformed') -or
    (Select-String -Path "$work/zero.log" -Pattern '^(check|sink|window),')) { throw 'Zero workers did not produce the expected typed refusal' }
Write-Host 'One worker accepted and zero refused with std.Malformed'

# Keep these checks on the CPU. A nonfinite value in one parameter must fail
# even if another parameter already supplied the largest finite error.
$probe = @'
import math, runpy, sys
import torch
ratio = runpy.run_path(sys.argv[1])["gradient_max_ratio"]
def cpu(values):
    return torch.tensor(values, dtype=torch.float32, device="cpu")
grads = [cpu([2.5]), cpu([1.0, 1.0])]
assert ratio(grads, cpu([2.0, 1.0, 1.0])) == 0.25
assert math.isinf(ratio(grads, cpu([2.0, 1.0])))
for value in (math.nan, math.inf, -math.inf):
    assert math.isinf(ratio(grads, cpu([2.0, value, 1.0])))
    assert math.isinf(ratio([grads[0], cpu([value, 1.0])], cpu([2.0, 1.0, 1.0])))
print("gradient controls passed")
'@
& $ReferencePython -I -B -c $probe "$PSScriptRoot/pytorch-comparison.py" *> "$work/gradient.log"
if ($LASTEXITCODE -or !(Select-String -Path "$work/gradient.log" -SimpleMatch 'gradient controls passed')) {
    throw "Invalid gradient checks. See $work/gradient.log"
}
Write-Host 'GPT gradient checks retained finite ratios and rejected truncation, NaN and infinities'

foreach ($high in 1600000,1600001) {
    $samples = foreach ($round in 1..3) {
        $middle = if ($round -eq 2) { $high } else { 1000000 }
        foreach ($ns in 1000,$middle,3000000) {
            [pscustomobject]@{ round = $round; reps = 200; ns = $ns; ns_per_call = [math]::Round($ns/200,1) }
        }
    }
    $spread = Get-RoundSpread $samples
    $note = Get-SpreadNote 'PyTorch' $spread
    if ($spread -ne $high/1000000d -or ($high -eq 1600000 -and $note) -or
        ($high -eq 1600001 -and $note -ne 'PyTorch round spread >1.6x')) { throw "Incorrect round spread $spread" }
}
Write-Host 'Round median spreads of 1.6 and 1.600001 fall on the expected sides of the threshold'
exit 0
