#Requires -Version 7.4
# Offline validation against the fixed protocol, independent of the measured host.
param([Parameter(Mandatory)][string]$Directory, [switch]$ChecksOnly)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$m = Get-Content -Raw "$Directory/manifest.json" | ConvertFrom-Json
$p = Get-Content -Raw "$PSScriptRoot/baseline-v1.json" | ConvertFrom-Json
if ($m.schema -ne 1 -or $m.revision -notmatch '^[0-9a-f]{40}$' -or
    ($m.protocol | ConvertTo-Json -Depth 12 -Compress) -cne ($p | ConvertTo-Json -Depth 12 -Compress)) {
    throw 'Invalid revision or protocol mismatch'
}
if (!$ChecksOnly -and ($m.status -ne 'complete' -or $m.cuda_requested -ne [bool]$m.gpu)) {
    throw 'Incomplete run'
}
function Read-Number($Value, [switch]$AllowZero) {
    if ("$Value" -notmatch '^\d+(\.\d+)?(e[+-]?\d+)?$' -or ![double]::IsFinite([double]$Value) -or
        (!$AllowZero -and [double]$Value -eq 0)) { throw "Invalid measurement '$Value'" }
    [double]$Value
}
function Get-Metric([string]$Line, [string]$Name, [switch]$AllowZero) {
    if ($Line -notmatch "(?:^| )$Name=(\S+)") { throw "Missing $Name in $Line" }
    Read-Number $Matches[1] -AllowZero:$AllowZero
}

$cpu = Get-Content "$Directory/cpu.log"
if ($cpu[0] -ne 'BloodTorch CPU size=small parameters=116544 seed=42 batch=16 context=128 train_tokens=532623 validation_tokens=8320' -or
    $cpu[1] -notlike 'step=0 *' -or $cpu[2] -notlike 'step=1 *' -or $cpu[3] -notlike 'step=5 *' -or
    $cpu[4] -notlike 'workers=4 *' -or $cpu[5] -notlike 'updates=5 tokens=10240 * reload=verified') {
    throw 'Unexpected CPU workload'
}
$loss = Get-Metric $cpu[5] validation
if ($loss -ge $p.cpu_smoke.max_validation_exclusive -or $loss -ge (Get-Metric $cpu[1] validation) -or
    $loss -ne (Get-Metric $cpu[-1] validation) -or (Get-Metric $cpu[3] train) -ge (Get-Metric $cpu[2] train)) {
    throw 'CPU smoke or independent reload failed'
}
$r = Get-Content -Raw "$Directory/resume.json" | ConvertFrom-Json
if ($r.seed -ne 42 -or $r.workers -ne 8 -or !$r.memory -or $r.merges -ne 8 -or $r.rate -ne 0.002 -or
    $r.train_sha256 -ne $p.cpu_replay.train_sha256 -or (Read-Number $r.step2_loss) -ne $r.replay_loss -or
    $r.step2_sha256 -notmatch '^[0-9A-F]{64}$' -or $r.step2_sha256 -ne $r.replay_sha256) {
    throw 'CPU resume mismatch'
}
if ($m.gpu) {
    $cuda = Get-Content "$Directory/cuda.log"
    if ($cuda.Count -ne 16 -or $cuda[0] -notmatch '^GPU library loss (\S+) -> (\S+), restored (\S+)$' -or
        (Read-Number $Matches[1]) -le (Read-Number $Matches[2]) -or
        [math]::Abs((Read-Number $Matches[2]) - (Read-Number $Matches[3])) -gt 0.0001) {
        throw 'CUDA library replay failed'
    }
    $limit = $p.cuda_check.absolute_error_exclusive
    $index = 1
    $shapes = @(
        'small parameters=116544 batch=16 context=128 vocab=257 memory=false'
        'medium parameters=826240 batch=16 context=128 vocab=257 memory=false'
        'large parameters=2718912 batch=16 context=128 vocab=257 memory=false'
        'small parameters=150336 batch=8 context=256 vocab=768 memory=true'
        'small parameters=166720 batch=4 context=512 vocab=1024 memory=true'
    )
    foreach ($shape in $shapes) {
        if ($cuda[$index] -ne "BloodTorch device=$($m.gpu.name) size=$shape fp32 seed=42" -or
            $cuda[$index+1] -notmatch '^workspace_bytes=[1-9]\d* generated_kernels=[1-9]\d*$') {
            throw "Missing CUDA check $shape"
        }
        $line = $cuda[$index+2]
        if ([math]::Abs((Get-Metric $line cpu_loss) - (Get-Metric $line gpu_loss)) -ge $limit.loss -or
            [math]::Abs((Get-Metric $line cpu_norm) - (Get-Metric $line gpu_norm)) -ge $limit.norm -or
            (Get-Metric $line max_grad_diff -AllowZero) -ge $limit.gradient -or
            (Get-Metric $line max_weight_diff -AllowZero) -ge $limit.weight) {
            throw "CUDA parity failed $shape"
        }
        $index += 3
    }
}
if ($ChecksOnly) { return }

$workers = @(Import-Csv "$Directory/workers.csv")
$groups = @(1,4,8)
if ($m.gpu) { $groups += 0 }
if ($workers.Count -ne 3*$groups.Count) { throw 'Missing worker round' }
foreach ($group in $groups) {
    $device = if ($group) { 'cpu' } else { $m.gpu.name }
    $rows = @($workers | Where-Object { $_.cpu_groups -ceq "$group" -and $_.device -ceq $device })
    if (($rows.round -join ',') -ne '1,2,3') { throw "Invalid worker rounds for group $group" }
    foreach ($row in $rows) {
        if ($row.train_sha256 -ne $p.workers.train_sha256 -or $row.held_out_sha256 -ne $p.workers.held_out_sha256) {
            throw "Worker fixture mismatch for group $group"
        }
        $ms = Read-Number $row.milliseconds
        $null = Read-Number $row.last_batch_loss
        if ((Read-Number $row.targets_per_second) -ne [math]::Round(51200000/$ms) -or
            (Read-Number $row.held_out_bits_per_byte) -gt $p.workers.max_bits_per_byte) {
            throw "Worker timing or quality failed for group $group"
        }
    }
    $median = ($rows | Sort-Object { [double]$_.milliseconds })[1]
    $quality = ($rows.held_out_bits_per_byte | Sort-Object { [double]$_ })[1]
    "Worker $device groups=$group median_ms=$($median.milliseconds) targets/s=$($median.targets_per_second) median_bits/byte=$quality"
}
if (!$m.gpu) { return }

$windows = @(Import-Csv "$Directory/standalone.csv")
if ($windows.Count -ne 45) { throw 'Incomplete standalone series' }
foreach ($size in 'small','medium','large') {
    $firstLoss = Get-Metric $cuda[@{small=3;medium=6;large=9}[$size]] cpu_loss
    $times = @()
    $scores = @()
    foreach ($round in 1..3) {
        $rows = @($windows | Where-Object { $_.size -ceq $size -and $_.round -ceq "$round" })
        if (($rows.through_step -join ',') -ne '125,225,325,425,525') { throw "Wrong windows $size $round" }
        foreach ($row in $rows) {
            if ($row.fixture_sha256 -ne $p.standalone.fixture_sha256.$size) { throw "Standalone fixture mismatch $size" }
            $null = Read-Number $row.ms_per_step
            $null = Read-Number $row.last_batch_loss
            if ((Read-Number $row.validation) -gt $p.standalone.max_validation -or
                $row.validation -ne $rows[0].validation -or $row.first_loss -ne $rows[0].first_loss -or
                [math]::Abs((Read-Number $row.first_loss) - $firstLoss) -ge 0.0001) {
                throw "Standalone loss mismatch $size $round"
            }
        }
        $times += ($rows.ms_per_step | Sort-Object { [double]$_ })[2]
        $scores += $rows[0].validation
    }
    $ms = [double]($times | Sort-Object { [double]$_ })[1]
    $quality = ($scores | Sort-Object { [double]$_ })[1]
    "Standalone $size median_ms/step=$ms targets/s=$([math]::Round(2048000/$ms)) median_nats/target=$quality"
}
