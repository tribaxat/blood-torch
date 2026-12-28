#Requires -Version 7.4
# Actual large runs require an explicit -Gpu. Default exercises one small CPU case.
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
. "$root/runtime/stream.ps1"
$dir = (New-Item -ItemType Directory "$root/runs/ladder-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$device=if ($Gpu) {'cuda'} else {'cpu'}
$train='The red kite is over the hill. Mia picks it up and walks home. '*64
$held=('Mia walks over the hill. The red kite is home. '*4).Substring(0,127)
$settings=[ordered]@{
    revision=git -C $root rev-parse HEAD; dirty=[bool](git -C $root status --porcelain)
    code_dirty=[bool](git -C $root status --porcelain -- '*.blood' '*.ps1')
    started_utc=[datetime]::UtcNow.ToString('o'); worker_sha256=(Get-FileHash "$root/runs/bloodtorch-$device.exe").Hash
    cpu=(Get-CimInstance Win32_Processor).Name.Trim()
    compiler=& "$root/.tools/bin/blood.exe" --version
    seed=42; rows=4; context=128; dtype='fp32'; rate=0.0003; workers=4; vocabulary=257
    targets_per_update=512; training_updates=32; min_improvement=0.1
    host_budget_bytes=8GB; device_budget_bytes=12GB; snapshot_budget_bytes=1600000000
    train_sha256=Get-BloodDigest ([Text.Encoding]::UTF8.GetBytes($train))
    held_sha256=Get-BloodDigest ([Text.Encoding]::UTF8.GetBytes($held))
}
if ($Gpu) { $settings.gpu=nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total --format=csv,noheader }
function Start-LadderWorker([string]$Backend,$Opening) {
    if ($Gpu -and (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue)) {
        throw 'Competing trainer'
    }
    $start=[Diagnostics.ProcessStartInfo]::new("$root/runs/bloodtorch-$Backend.exe")
    $start.UseShellExecute=$false
    $start.CreateNoWindow=$true
    $start.RedirectStandardInput=$true
    $start.RedirectStandardOutput=$true
    $cuda=if ($env:BLOODTORCH_CUDA){$env:BLOODTORCH_CUDA}else{"$root/.tools/cu13"}
    $start.Environment['PATH']="$cuda\bin\x86_64;$cuda\bin;$env:Path"
    $start.Environment['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    $start.Environment['CUDA_VISIBLE_DEVICES']='0'
    $proc=[Diagnostics.Process]::Start($start)
    try {
        $intro=Invoke-BloodPacket $proc $Opening
        if ($intro.params -ne $plan.config.params -or $intro.config.context -ne 128 -or
            ($intro.device -eq 'cpu') -ne ($Backend -eq 'cpu')) { throw 'Unexpected model' }
        return $proc
    } catch {
        if (!$proc.HasExited) { $proc.Kill($true) }
        $proc.Dispose()
        throw
    }
}
function Sample-Ladder($Process,[string]$Phase) {
    $Process.Refresh()
    $used=$null
    if ($Gpu -and $Phase -ne 'export') {
        $used=[int](nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
    }
    [pscustomobject]@{size=$size;phase=$Phase;host_peak_bytes=$Process.PeakWorkingSet64;gpu_used_mib=$used} |
        Export-Csv "$dir/memory.csv" -Append
}
function Step-Ladder($Process,[int]$Index,[string]$Phase) {
    $clock=[Diagnostics.Stopwatch]::StartNew()
    $answer=Invoke-BloodPacket $Process @{op='step';rate=$settings.rate}
    $clock.Stop()
    if ($answer.step -ne $Index -or $answer.targets -ne 512 -or $answer.loss -le 0 -or
        ![double]::IsFinite($answer.loss)) { throw 'Nonfinite or missing training update' }
    $row=[pscustomobject]@{size=$size;phase=$Phase;step=$Index;loss=$answer.loss;ms=$clock.Elapsed.TotalMilliseconds}
    $row | Export-Csv "$dir/windows.csv" -Append
    $row
}
$sizes=if ($Gpu){'10x512','12x672','16x800'}else{'1x32'}
$settings | ConvertTo-Json | Set-Content "$dir/manifest.json"
foreach ($size in $sizes) {
    $stage = 'plan'
    $run=[ordered]@{size=$size;status='running'}
    try {
        $plan=& "$root/bloodtorch.exe" plan $size 4 128 257 4 | ConvertFrom-Json
        $run.plan=$plan
        if ($Gpu) {
            if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory*1KB -lt 8GB -or
                [IO.DriveInfo]::new([IO.Path]::GetPathRoot($dir)).AvailableFreeSpace -lt 8GB) {throw 'Host or disk headroom'}
            $free=[int](nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
            if ($free*1MB -lt $plan.plan.cuda.workspace+1GB) { throw 'GPU headroom' }
            $run.gpu_before_mib=[int](nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
        }
        $open=@{size=$size;docs=@($train);rows=4;context=128;workers=4;seed=42
            host_budget_bytes=8GB;device_budget_bytes=12GB;snapshot_budget_bytes=1600000000}
        $score=@{op='score';docs=@($held)}
        $checkpoint="$dir/$size.btr"
        $export="$dir/$size.bt"
        $wall=[Diagnostics.Stopwatch]::StartNew()
        $stage='smoke'
        $proc=Start-LadderWorker $device $open
        try {
            $run.initial=(Invoke-BloodPacket $proc $score).bits
            $first=Step-Ladder $proc 1 'smoke'
            Sample-Ladder $proc 'smoke'
            $stage='snapshot'
            $null=Invoke-BloodPacket $proc @{op='save';resume=$true;versioned=$true;path=$checkpoint}
            $run.snapshot_bytes=(Get-Item $checkpoint).Length
            $run.snapshot_sha256=(Get-FileHash $checkpoint).Hash
            $control=Step-Ladder $proc 2 'control'
            Sample-Ladder $proc 'control'
        } finally { Stop-BloodStreamWorker $proc }
        $stage='resume'
        $open.base=$checkpoint
        $open.resume=$true
        $proc=Start-LadderWorker $device $open
        try {
            $again=Step-Ladder $proc 2 'resumed'
            $run.replay_delta=[math]::Abs($control.loss-$again.loss)
            if ($run.replay_delta -gt 0.0001 -or (!$Gpu -and $run.replay_delta)) { throw 'Next update mismatch' }
            $stage='training'
            $time=$first.ms+$again.ms
            foreach ($step in 3..32) {
                $item=Step-Ladder $proc $step 'resumed'
                $time+=$item.ms
                if ($step%8 -eq 0) { Sample-Ladder $proc "step-$step" }
            }
            $run.training_ms=$time
            $run.targets_s=[math]::Round(16384000/$time)
            $stage='quality'
            $run.final=(Invoke-BloodPacket $proc $score).bits
            if (!$run.final -or ![double]::IsFinite($run.final) -or $run.initial-$run.final -lt 0.1) { throw 'Quality gate failed' }
            $stage='export'
            $null=Invoke-BloodPacket $proc @{op='save';versioned=$true;path=$export}
            $run.export_sha256=(Get-FileHash $export).Hash
            Sample-Ladder $proc 'save'
        } finally { Stop-BloodStreamWorker $proc }
        $stage='reload'
        $proc=Start-LadderWorker cpu @{docs=@();base=$export;snapshot_budget_bytes=1600000000;rows=4;workers=4}
        try {
            $run.reloaded=(Invoke-BloodPacket $proc $score).bits
            if ($run.reloaded -ne $run.final) { throw 'Reload mismatch' }
            Sample-Ladder $proc 'export'
        } finally { Stop-BloodStreamWorker $proc }
        $wall.Stop()
        $run.elapsed_ms=$wall.Elapsed.TotalMilliseconds
        $run.status='passed'
        "$size $($run.initial) -> $($run.final), $($run.targets_s) targets/s, replay delta $($run.replay_delta)"
    } catch {
        $run.status='failed'
        $run.failed_stage=$stage
        $_ | Out-String | Set-Content "$dir/failure.log"
        throw
    } finally { $run | ConvertTo-Json -Depth 7 | Set-Content "$dir/$size.json" }
}
