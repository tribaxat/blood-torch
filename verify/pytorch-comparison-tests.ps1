#Requires -Version 7.4
# Run after a local -Smoke. Test copies only, leaving the original run intact.
param([Parameter(Mandatory)][string]$Run)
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
if (!$meta.smoke -or $meta.protocol_version -ne 3 -or !(Test-Path "$dir/NOT-FOR-PUBLICATION.txt")) {
    throw 'Provide a local protocol 3 smoke run with fixtures and the built Blood program'
}
$work = (New-Item -ItemType Directory -Path "$root/runs/comparison-tests-$([guid]::NewGuid())").FullName
Write-Host "Smoke checks in runs/$(Split-Path $work -Leaf)"
$files = 'windows.csv','checks.csv','unavailable.csv','gpu-activity.csv','environment.json','NOT-FOR-PUBLICATION.txt'
foreach ($file in $files) { Copy-Item -LiteralPath "$dir/$file" -Destination $work }
$checks = @(Import-Csv "$work/checks.csv")
$windows = @(Import-Csv "$work/windows.csv")
$missing = @(Import-Csv "$work/unavailable.csv")
$activity = @(Import-Csv "$work/gpu-activity.csv")
Assert-ComparisonPlan $meta $checks $missing $windows $activity
& pwsh -NoProfile -File "$PSScriptRoot/pytorch-comparison-report.ps1" -Run $work *> "$work/control.log"
if ($LASTEXITCODE -or !(Select-String -Path "$work/report.md" -SimpleMatch 'SMOKE RUN') -or
    @(Import-Csv "$work/report.csv").Count -ne $(if ($meta.cuda) { 152 } else { 136 })) { throw 'Smoke report control failed' }

function Test-PlanRefusal($Name, $Expected, $BadChecks, $BadWindows, $BadActivity) {
    $copy = (New-Item -ItemType Directory -Path "$work/$Name").FullName
    foreach ($file in 'environment.json','unavailable.csv','NOT-FOR-PUBLICATION.txt') {
        Copy-Item -LiteralPath "$work/$file" -Destination $copy
    }
    $BadChecks | Export-Csv "$copy/checks.csv" -NoTypeInformation
    $BadWindows | Export-Csv "$copy/windows.csv" -NoTypeInformation
    $BadActivity | Export-Csv "$copy/gpu-activity.csv" -NoTypeInformation
    $refusal = $null
    try { Assert-ComparisonPlan $meta $BadChecks $missing $BadWindows $BadActivity }
    catch { $refusal = $_.Exception.Message }
    if ($refusal -notlike "*$Expected*") { throw "Wrong driver refusal for $Name ($refusal)" }
    & pwsh -NoProfile -File "$PSScriptRoot/pytorch-comparison-report.ps1" -Run $copy *> "$copy/rejection.log"
    if ($LASTEXITCODE -ne 1 -or !(Select-String -Path "$copy/rejection.log" -SimpleMatch $Expected) -or
        (Test-Path "$copy/report.csv") -or (Test-Path "$copy/report.md")) { throw "Wrong report refusal for $Name" }
    Write-Host "Driver and report rejected $Name ($refusal)"
}

$partial = @($windows | Where-Object { !($_.case -eq 'add_row_s' -and $_.variant -eq 'parallel') })
Test-PlanRefusal variant 'Missing planned variant window' $checks $partial $activity
$partial = @($checks | Where-Object { !($_.case -eq 'add_row_s' -and $_.phase -eq 'check' -and $_.what -eq 'parallel_vs_library') })
Test-PlanRefusal check 'Missing planned check' $partial $windows $activity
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
