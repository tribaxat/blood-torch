#Requires -Version 7.4
# BeforeBin must contain both workers built from the specified base revision.
param([Parameter(Mandatory)][string]$BeforeBin, [switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/accum-timing-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$inputs = @(0..2063 | ForEach-Object { (($_*17+$_*$_+42)%61)+64 })
$held = 'A short held-out sentence.'
function Get-Digest([string]$Value) {
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($Value)))
}
function Get-Vram {
    $v = nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits
    if ($v -notmatch '^\d+$') { throw 'No GPU measurement' }
    [long]$v
}
$meta = [ordered]@{
    before='2e19f970e893fd2dce0af6a03cdf6fbbbcfc9099'; after=git -C $root rev-parse HEAD
    dirty=[bool](git -C $root status --porcelain)
    code_dirty=[bool](git -C $root status --porcelain -- '*.blood' '*.ps1')
    started_utc=[datetime]::UtcNow.ToString('o')
    model='small'; seed=42; workers=8; dtype='FP32'; context=128; effective_rows=16; rate=0.002
    train_sha256=Get-Digest ($inputs -join ','); held_out_sha256=Get-Digest $held
    warmups=5; timed_updates=25; timed_targets=51200; rounds=3
    boundaries='request through reply for every packet, excluding initialization, parsing, measurements, score and shutdown'
    compiler=& "$root/.tools/bin/blood.exe" --version
    cpu=(Get-CimInstance Win32_Processor).Name.Trim()
}
if ($Gpu) { $meta.gpu = nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total --format=csv,noheader }
$meta | ConvertTo-Json | Set-Content "$dir/manifest.json"
function Measure-Case([string]$Device,[string]$Case,[int]$Round) {
    if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
        throw 'Concurrent trainer. Reject this series.'
    }
    $bin = if ($Case -eq 'before') { $BeforeBin } else { "$root/runs" }
    $file = (Resolve-Path "$bin/bloodtorch-$Device.exe").Path
    $hash = (Get-FileHash $file).Hash
    $accumulate = $Case -in 'full','split'
    $rows = if ($Case -eq 'split') { 8 } else { 16 }
    $session = @{size='small';seed=42;workers=8;context=128;rows=$rows;docs=@()}
    if ($accumulate) { $session.accumulate=$true }
    $requests = if ($accumulate) {
        @{op='begin';targets=2048;rate=0.002}
        for ($i=0;$i -lt 16;$i+=$rows) { @{op='micro';windows=$inputs[($i*129)..(($i+$rows)*129-1)]} }
    } else { @{op='step';windows=$inputs;rate=0.002} }
    $wire = @($requests | ForEach-Object { ConvertTo-Json -InputObject $_ -Compress })
    $start = [Diagnostics.ProcessStartInfo]::new($file)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $vram = $null
    $delta = $null
    if ($Device -eq 'cuda') {
        $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
        $start.Environment['PATH'] = "$cuda\bin\x86_64;$cuda\bin;$env:Path"
        $start.Environment['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
        $start.Environment['CUDA_VISIBLE_DEVICES']='0'
        $vram = Get-Vram
    }
    $p = [Diagnostics.Process]::Start($start)
    try {
        $p.StandardInput.WriteLine(($session | ConvertTo-Json -Compress))
        $intro = $p.StandardOutput.ReadLine() | ConvertFrom-Json
        if ($intro.params -ne 116544 -or $intro.rows -ne $rows -or ($intro.device -eq 'cpu') -ne ($Device -eq 'cpu')) {
            throw 'Unexpected backend or shape'
        }
        $p.StandardInput.WriteLine('{"op":"plan"}')
        $plan = $p.StandardOutput.ReadLine() | ConvertFrom-Json
        $answers = [string[]]::new(30*$wire.Count)
        $j=0
        for ($i=0;$i -lt 30;$i++) {
            if ($i -eq 5) { $timer=[Diagnostics.Stopwatch]::StartNew() }
            foreach ($line in $wire) {
                $p.StandardInput.WriteLine($line)
                $answers[$j++] = $p.StandardOutput.ReadLine()
            }
        }
        $timer.Stop()
        $p.Refresh()
        $peak = $p.PeakWorkingSet64
        if ($Device -eq 'cuda') { $delta = (Get-Vram)-$vram }
        for ($i=0;$i -lt $answers.Count;$i++) {
            $answer=$answers[$i] | ConvertFrom-Json
            $expected = [math]::Floor(($i+1)/$wire.Count)
            if ($answer.error -or $answer.step -ne $expected) { throw 'Wrong update boundary' }
            if (($i+1)%$wire.Count -eq 0 -and ($answer.targets -ne 2048 -or $answer.loss -le 0 -or
                ![double]::IsFinite($answer.loss))) { throw 'Invalid update' }
        }
        $p.StandardInput.WriteLine((@{op='score';docs=@($held)} | ConvertTo-Json -Compress))
        $score = $p.StandardOutput.ReadLine() | ConvertFrom-Json
        $p.StandardInput.WriteLine('quit')
        if (!$p.WaitForExit(15000) -or $p.ExitCode -or $score.bits -le 0 -or ![double]::IsFinite($score.bits)) { throw 'Incomplete trial' }
        if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
            throw 'Overlapping trainer'
        }
        [pscustomobject]@{
            device=$Device;mode=$Case;round=$Round;rows=$rows;packets=$wire.Count
            milliseconds=$timer.Elapsed.TotalMilliseconds;targets_s=[math]::Round(51200/$timer.Elapsed.TotalSeconds)
            last_loss=$answer.loss;held_out_bits_per_byte=$score.bits;host_peak_bytes=$peak
            device_delta_mib=$delta;workspace_bytes=$(if($Device -eq 'cuda'){$plan.cuda.workspace});binary_sha256=$hash
        }
    } finally {
        if (!$p.HasExited) { $p.Kill($true) }
        $p.Dispose()
    }
}
$devices = @('cpu')
if ($Gpu) { $devices += 'cuda' }
$modes = 'before','disabled','full','split'
foreach ($round in 1..3) {
    foreach ($device in $devices) {
        for ($i=0;$i -lt $modes.Count;$i++) {
            $row = Measure-Case $device $modes[($i+$round-1)%4] $round
            $row | Export-Csv "$dir/trials.csv" -Append
            "$device $($row.mode) $round $($row.targets_s) targets/s"
        }
    }
}
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
$meta | ConvertTo-Json | Set-Content "$dir/manifest.json"
