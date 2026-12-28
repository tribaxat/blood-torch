#Requires -Version 7.4
# The fixed protocol and thresholds are in docs/pilot.md.
param([switch]$PrepareOnly)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root = Split-Path -Parent $PSScriptRoot
. "$root/runtime/stream.ps1"
$bin = "$root/runs"
$dir = (New-Item -ItemType Directory "$bin/pilot-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$names='Mia','Ana','Tom','Sam'
$colors='red','gold','blue','green'
$items='kite','boat','leaf','cup'
function Write-PilotDocument([string]$Name,[string]$Text) {
    [IO.File]::WriteAllText("$dir/$Name",$Text)
    [pscustomobject]@{name=$Name;sha256=(Get-FileHash "$dir/$Name").Hash}
}
$train = foreach ($j in 0..3) {
    $text = [Text.StringBuilder]::new()
    for ($i=0;$text.Length -lt 4095;$i++) {
        $actor=$names[($i+$j)%4]
        $color=$colors[($i+2*$j)%4]
        $item=$items[(3*$i+$j)%4]
        $null=$text.Append("$actor has a $color $item. $actor walks home. ")
    }
    Write-PilotDocument "train-$j.txt" $text.ToString(0,4095)
}
$validation = 'Mia has a blue boat. Ana walks home. Sam has a red cup. Tom walks home. '*8
$dataset=[ordered]@{version=1;seed=73;tokenizer='byte257';train=$train;validation=@(Write-PilotDocument 'valid.txt' $validation)}
$dataset | ConvertTo-Json -Depth 5 | Set-Content "$dir/dataset.json"
function Open-Pilot($Cursor) {
    Open-BloodStream -Directory $dir -Manifest $dataset -Context 128 -Rows 4 -Cursor $Cursor
}
$firstStream=Open-Pilot
if ($PrepareOnly) { Write-Output $firstStream.Cursor.identity; return }
function Assert-Idle {
    if (Get-Process -Name bloodtorch,bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu -ErrorAction SilentlyContinue) {
        throw 'Concurrent trainer detected'
    }
}
function Get-UsedMiB {
    $n = nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits
    if ($n -notmatch '^\d+$') { throw 'No GPU reading' }
    [int]$n
}
function Record-Usage($Process,[string]$Phase) {
    $Process.Refresh()
    $vram=$null
    if ($Phase.StartsWith('cuda')) { $vram=Get-UsedMiB }
    [pscustomobject]@{phase=$Phase;peak_working_set_bytes=$Process.PeakWorkingSet64;whole_gpu_mib=$vram} |
        Export-Csv -Append "$dir/memory.csv"
}
function Invoke-PilotStep($Stream,$Process,[string]$Phase,[int]$Index) {
    $watch=[Diagnostics.Stopwatch]::StartNew()
    $b=Read-BloodBatch $Stream
    $null=Invoke-BloodPacket $Process @{op='begin';targets=$b.targets;rate=0.001}
    $a=Invoke-BloodPacket $Process @{op='micro';windows=$b.windows;mask=$b.mask}
    if (!$a.committed -or $a.step -ne $Index -or $a.targets -ne 512 -or $a.loss -le 0 -or
        ![double]::IsFinite($a.loss) -or ![double]::IsFinite($a.norm) -or $a.norm -le 0) { throw 'Invalid pilot update' }
    Complete-BloodBatch $Stream
    $watch.Stop()
    $row = [pscustomobject]@{phase=$Phase;step=$a.step;shard=$b.name;offset=$b.offset;targets=$a.targets
        loss=$a.loss;norm=$a.norm;milliseconds=$watch.Elapsed.TotalMilliseconds}
    $row | Export-Csv -Append "$dir/steps.csv"
    $row
}
function Get-Gradients([string]$Path,[double]$Norm) {
    $reader=[IO.BinaryReader]::new([IO.File]::OpenRead($Path))
    try {
        # 52-byte explicit-row BTR3 header, raw FP32 weights, then step/RNG.
        if ([Text.Encoding]::ASCII.GetString($reader.ReadBytes(4)) -ne 'BTR3') { throw 'Bad pilot snapshot' }
        $clip=[math]::Min(1.0,1.0/($Norm+1e-6))
        foreach ($k in 0,1024,20800,81920,82240,83520,1000000,5000000,9945920,9946559) {
            $reader.BaseStream.Position=52+9946560*4+16+4*$k
            $reader.ReadSingle()/(0.1*$clip)
        }
    } finally { $reader.Dispose() }
}
$meta=[ordered]@{
    revision=git -C $root rev-parse HEAD;dirty=[bool](git -C $root status --porcelain)
    sources_dirty=[bool](git -C $root status --porcelain -- '*.ps1' '*.blood')
    started_utc=[datetime]::UtcNow.ToString('o');compiler=& "$root/.tools/bin/blood.exe" --version
    cpu=(Get-CimInstance Win32_Processor).Name.Trim();gpu=nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total --format=csv,noheader
    plan=& "$root/bloodtorch.exe" plan 8x320 4 128 257 4 | ConvertFrom-Json
    seed=42; rate=0.001; updates=32; training_targets=16384; minimum_improvement_bits_per_byte=0.5
    dataset_identity=$firstStream.Cursor.identity;status='running'
}
$meta | ConvertTo-Json -Depth 6 | Set-Content "$dir/manifest.json"
if ($meta.plan.config.params -ne 9946560) { throw 'Wrong pilot parameter count' }
Assert-Idle
& "$root/gpu/run.ps1" check-batch 8x320 4 128 | Tee-Object "$dir/check.log"
$score=@{op='score';docs=@($validation)}
$first=@{}
$grads=@{}
foreach ($device in 'cpu','cuda') {
    Assert-Idle
    $gpu=$device -eq 'cuda'
    $stream=Open-Pilot
    $restart="$dir/$device.btr"
    $checkpoint="$dir/$device-step2.btr"
    if ($gpu) { $meta.before_mib=Get-UsedMiB }
    $wall=[Diagnostics.Stopwatch]::StartNew()
    $proc=Start-BloodStreamWorker -Stream $stream -Bin $bin -Size 8x320 -Gpu:$gpu
    try {
        if ($gpu) {
            $meta.initial=Invoke-BloodPacket $proc $score
            $meta.active_plan=Invoke-BloodPacket $proc @{op='plan'}
            Record-Usage $proc 'cuda-ready'
        }
        $first[$device]=Invoke-PilotStep $stream $proc $device 1
        $pair=Save-BloodStream $proc $stream $restart
        $meta["$device-step1-sha256"]=$pair.model_sha256
        $grads[$device]=@(Get-Gradients $restart $first[$device].norm)
        $before=Invoke-PilotStep $stream $proc "$device-control" 2
        $original=Save-BloodStream $proc $stream $checkpoint
        Record-Usage $proc "$device-control"
    } finally { Stop-BloodStreamWorker $proc }
    $cursor=(Get-Content -Raw "$restart.json" | ConvertFrom-Json).cursor
    $stream=Open-Pilot $cursor
    $proc=Start-BloodStreamWorker -Stream $stream -Bin $bin -Size 8x320 -Gpu:$gpu -Resume $restart
    try {
        $after=Invoke-PilotStep $stream $proc "$device-resumed" 2
        $copy=Save-BloodStream $proc $stream "$dir/$device-replay.btr"
        $meta["$device-control-sha256"]=$original.model_sha256
        $meta["$device-replay-sha256"]=$copy.model_sha256
        if (!$gpu -and ($before.loss -ne $after.loss -or $original.model_sha256 -ne $copy.model_sha256)) {
            throw 'CPU replay changed'
        }
        if ($gpu -and [math]::Abs($after.loss-$before.loss) -gt 0.0001) { throw 'CUDA replay changed' }
        Record-Usage $proc "$device-resumed"
        if ($gpu) {
            $elapsed = $first.cuda.milliseconds+$after.milliseconds
            foreach ($index in 3..32) {
                $step = Invoke-PilotStep $stream $proc 'cuda-resumed' $index
                $elapsed += $step.milliseconds
                if ($index%8 -eq 0) { Record-Usage $proc "cuda-$index" }
            }
            if ($stream.Cursor.epoch -ne 1 -or $stream.Cursor.offset -ne 0 -or $stream.Cursor.shard -ne 0) { throw 'Data budget mismatch' }
            $meta.training_ms=$elapsed
            $meta.targets_per_second=[math]::Round(16384000/$elapsed)
            $meta.final=Invoke-BloodPacket $proc $score
            $export="$dir/final.bt"
            $null=Invoke-BloodPacket $proc @{op='save';versioned=$true;path=$export}
            $meta.export_sha256=(Get-FileHash $export).Hash
            Record-Usage $proc 'cuda-export'
        }
    } finally { Stop-BloodStreamWorker $proc }
    if ($gpu) {
        $reload=[Diagnostics.ProcessStartInfo]::new("$bin/bloodtorch-cpu.exe")
        $reload.UseShellExecute=$false
        $reload.CreateNoWindow=$true
        $reload.RedirectStandardInput=$true
        $reload.RedirectStandardOutput=$true
        $proc=[Diagnostics.Process]::Start($reload)
        try {
            $intro=Invoke-BloodPacket $proc @{docs=@();base=$export}
            if ($intro.params -ne 9946560) { throw 'Wrong exported model size' }
            $meta.reloaded=Invoke-BloodPacket $proc $score
            $meta.generated=(Invoke-BloodPacket $proc @{op='generate';prompt='Mia has a';temperature=0;length=48}).text
            Record-Usage $proc 'cpu-export'
        } finally { Stop-BloodStreamWorker $proc }
    }
    $wall.Stop()
    $meta["$device-wall-ms"]=$wall.Elapsed.TotalMilliseconds
    Assert-Idle
}
$meta.cpu_gradients=$grads.cpu
$meta.cuda_gradients=$grads.cuda
$meta | ConvertTo-Json -Depth 6 | Set-Content "$dir/manifest.json"
for ($i=0;$i -lt 10;$i++) {
    if (![double]::IsFinite($grads.cuda[$i]) -or [math]::Abs($grads.cpu[$i]-$grads.cuda[$i]) -ge 0.00005) {
        throw "First-moment gradient mismatch $i"
    }
}
if ([math]::Abs($first.cpu.loss-$first.cuda.loss) -ge 0.0001 -or [math]::Abs($first.cpu.norm-$first.cuda.norm) -ge 0.0005) {
    throw 'Streamed parity failed'
}
if ($meta.reloaded.bits -ne $meta.final.bits -or ![double]::IsFinite($meta.final.bits) -or
    $meta.initial.bits-$meta.final.bits -lt 0.5) { throw 'Quality or reload gate failed' }
$meta.status='complete'
$meta.finished_utc=[datetime]::UtcNow.ToString('o')
$meta | ConvertTo-Json -Depth 6 | Set-Content "$dir/manifest.json"
Write-Output "bits/byte $($meta.initial.bits) -> $($meta.final.bits), $($meta.targets_per_second) targets/s, sample $($meta.generated)"
