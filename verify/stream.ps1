#Requires -Version 7.4
param([switch]$Large,[switch]$Gpu,[switch]$Measure)
$ErrorActionPreference='Stop'
$root = Split-Path -Parent $PSScriptRoot
. "$root/runtime/stream.ps1"
$bin = "$root/runs"
$dir = (New-Item -ItemType Directory "$bin/stream-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
function New-Shard([string]$Name,[string]$Text) {
    $path = Join-Path $dir $Name
    [IO.File]::WriteAllText($path,$Text)
    [pscustomobject]@{name=$Name;sha256=(Get-FileHash $path).Hash}
}
function Assert-Failure([scriptblock]$Action,[string]$Expected) {
    try { $null = & $Action } catch {
        if ($_.Exception.Message -notlike "*$Expected*") { throw }
        return
    }
    throw "Expected refusal $Expected"
}
# Feed synthetic JSON lines through the same packet reader used with a real worker.
function Invoke-StreamReplyProbe([string]$Lines,[int]$Targets=128) {
    $probe = [pscustomobject]@{HasExited=$false;StandardInput=[IO.StringWriter]::new();StandardOutput=[IO.StringReader]::new($Lines)}
    try {
        Invoke-BloodBatch $probe @{targets=$Targets;capacity=128;windows=@(0..128);mask=@(1)*$Targets+@(0)*(128-$Targets)}
    } finally {
        $probe.StandardInput.Dispose()
        $probe.StandardOutput.Dispose()
    }
}
$valid = '{"targets":128,"step":1,"loss":2.5}'
if ((Invoke-StreamReplyProbe $valid).loss -ne 2.5) { throw 'Full batch control failed' }
foreach ($badReply in @(
    '{"targets":128,"step":1}'
    '{"targets":128,"step":1,"loss":null}'
    '{"targets":128,"step":1,"loss":"2.5"}'
    '{"targets":128,"step":1,"loss":true}'
    '{"targets":128,"step":1,"loss":1e400}'
    '{"targets":128,"step":-1,"loss":2.5}'
    '{"targets":128,"step":1.5,"loss":2.5}'
    '{"targets":"128","step":1,"loss":2.5}'
    '{"targets":127,"step":1,"loss":2.5}'
)) { Assert-Failure { Invoke-StreamReplyProbe $badReply } 'Invalid batch reply' }
$begin = '{"step":3,"remaining":1}'
$tail = '{"step":4,"remaining":0,"committed":true,"targets":1,"chunks":1,"loss":0.25}'
if ((Invoke-StreamReplyProbe "$begin`n$tail" 1).step -ne 4) { throw 'Tail batch control failed' }
Assert-Failure { Invoke-StreamReplyProbe "{}`n$tail" 1 } 'Invalid begin reply'
foreach ($badReply in @(
    $tail.Replace('true','"false"')
    $tail.Replace('true','false')
    $tail.Replace('"step":4','"step":3')
    $tail.Replace('"remaining":0','"remaining":1')
    $tail.Replace('"chunks":1','"chunks":2')
)) { Assert-Failure { Invoke-StreamReplyProbe "$begin`n$badReply" 1 } 'Incomplete update' }
Write-Output 'Full and tail batch acknowledgements reject incomplete, mistyped or inconsistent replies'
$training = @(
    New-Shard a.txt (('a'*127)+'🪁 red kite '+('žaba '*243))
    New-Shard b.txt ('Still water and a circle of reeds. '*41)
    New-Shard c.txt ('a'*512)
    New-Shard d.txt ('cat'*85)
)
$manifest = [pscustomobject]@{
    version=1;seed=42;tokenizer='byte257';train=$training
    validation=@(New-Shard validation.txt 'An unseen kite above the water.')
}
$manifest | ConvertTo-Json -Depth 6 | Set-Content "$dir/manifest.json"
function Open-TestStream($Cursor) {
    Open-BloodStream -Directory $dir -Manifest $manifest -Rows 4 -Context 128 -Cursor $Cursor
}
function Start-TestWorker($Stream,[string]$Restore) {
    Start-BloodStreamWorker -Stream $Stream -Bin $bin -Size 1x32 -Gpu:$Gpu -Resume $Restore
}
$stream = Open-TestStream
$proc = Start-TestWorker $stream
try {
    # Independent reference from the worker's in-memory tokenizer.
    $reference = @{}
    foreach ($item in $training) {
        $doc = [IO.File]::ReadAllText("$dir/$($item.name)")
        $reference[$item.name] = @((Invoke-BloodPacket $proc @{op='encode';docs=@($doc)}).ids)+@(256)
    }
    $first = Read-BloodBatch $stream
    Assert-Failure { Read-BloodBatch $stream } 'outstanding'
    Assert-Failure { Save-BloodStream $proc $stream "$dir/pending.btr" } 'outstanding'
    Complete-BloodBatch $stream -Discard
    $packets = [Collections.Generic.List[object]]::new()
    $losses = [Collections.Generic.List[double]]::new()
    $totals = @{}
    $checkpoint = "$dir/step.btr"
    while ($stream.Cursor.epoch -lt 3) {
        $b = Read-BloodBatch $stream
        $ref = $reference[$b.name]
        if (!$ref) { throw 'Evaluation document entered training' }
        $length = [math]::Min(512,$ref.Length-1-$b.offset)
        if ($b.targets -ne $length -or $b.mask.Length -ne 128*[math]::Ceiling($length/128)) { throw 'Target count' }
        for ($i=0;$i -lt $b.mask.Length;$i++) {
            $pos = $i+[int][math]::Floor($i/128)
            if ($b.mask[$i] -ne [int]($i -lt $length)) { throw 'Mask mismatch' }
            if ($i -lt $length -and ($b.windows[$pos] -ne $ref[$b.offset+$i] -or
                $b.windows[$pos+1] -ne $ref[$b.offset+$i+1])) { throw 'Token mismatch' }
        }
        $answer=Invoke-BloodBatch $proc $b
        $packets.Add($b)
        $losses.Add($answer.loss)
        $totals[$b.name]+=$b.targets
        Complete-BloodBatch $stream
        if ($packets.Count -eq 2) { $pair=Save-BloodStream $proc $stream $checkpoint }
    }
    foreach ($item in $training) {
        if ($totals[$item.name] -ne 3*($reference[$item.name].Length-1)) { throw 'Skipped or repeated target' }
    }
    $final=Save-BloodStream $proc $stream "$dir/final.btr"
} finally { Stop-BloodStreamWorker $proc }
$sidecar = Get-Content -Raw "$checkpoint.json" | ConvertFrom-Json
$resumed = Open-TestStream $sidecar.cursor
$proc = Start-TestWorker $resumed $checkpoint
$largest=0.0
try {
    for ($i=$pair.step;$i -lt $packets.Count;$i++) {
        $b=Read-BloodBatch $resumed
        if ($b.name -ne $packets[$i].name -or $b.offset -ne $packets[$i].offset -or
            ($b.windows -join ',') -ne ($packets[$i].windows -join ',')) { throw 'Draw order changed' }
        $answer=Invoke-BloodBatch $proc $b
        $largest=[math]::Max($largest,[math]::Abs($answer.loss-$losses[$i]))
        Complete-BloodBatch $resumed
    }
    $end=Save-BloodStream $proc $resumed "$dir/replayed.btr"
    if (!$Gpu -and ($largest -ne 0 -or $end.model_sha256 -ne $final.model_sha256)) { throw 'CPU stream replay changed' }
    if ($Gpu -and $largest -gt 0.001) { throw 'GPU replay exceeded 0.001 nats/target' }
} finally { Stop-BloodStreamWorker $proc }
Write-Output "Repeated $($packets.Count) draws over 3 epochs, post-resume max loss error $largest"
$unmatched = Open-TestStream
Assert-Failure { Start-TestWorker $unmatched $checkpoint } 'cursor mismatch'
$checkpointDigest = (Get-FileHash $checkpoint).Hash
if ($checkpointDigest -ne $sidecar.model_sha256) { throw 'Saved checkpoint digest changed' }
$manifest.seed=43
Assert-Failure { Open-TestStream $sidecar.cursor } 'Cursor does not match'
$manifest.seed=42
$manifest.tokenizer='unrecognized'
Assert-Failure { Open-TestStream } 'Unsupported stream manifest'
$manifest.tokenizer='byte257'
$validation = $manifest.validation
$manifest.validation=@([pscustomobject]@{name='duplicate.txt';sha256=$training[0].sha256})
Assert-Failure { Open-TestStream } 'overlap'
$manifest.validation=$validation
$invalid = [byte[]]@(195,40)
[IO.File]::WriteAllBytes("$dir/invalid.txt",$invalid)
$bad = @{name='invalid.txt';sha256=(Get-FileHash "$dir/invalid.txt").Hash}
$accepted = $false
try { $null = Read-BloodShard $dir $bad; $accepted = $true } catch {
    if ($_.Exception.GetBaseException() -isnot [Text.DecoderFallbackException]) { throw }
}
if ($accepted) { throw 'Invalid UTF-8 accepted' }
$original = [IO.File]::ReadAllBytes("$dir/a.txt")
try {
    [IO.File]::WriteAllText("$dir/a.txt",'changed')
    Assert-Failure { Open-TestStream $sidecar.cursor } 'Changed shard'
    $training[0].name = 'missing.txt'
    Assert-Failure { Open-TestStream $sidecar.cursor } 'Missing shard'
} finally {
    $training[0].name = 'a.txt'
    [IO.File]::WriteAllBytes("$dir/a.txt",$original)
}
if ($Large) {
    # The complete generated corpus is larger than one 128 MiB worker request.
    $big = [pscustomobject]@{version=1;seed=73;tokenizer='byte257';validation=$validation;train=@(
        foreach ($i in 0..32) { New-Shard "big$i.txt" ("$i " + ('abcdefgh '*456000)) }
    )}
    $big | ConvertTo-Json -Depth 5 | Set-Content "$dir/large-manifest.json"
    $walk = Open-BloodStream -Directory $dir -Manifest $big -Rows 128 -Context 512
    foreach ($pass in 1..3) {
        $total=0L
        $watch=[Diagnostics.Stopwatch]::StartNew()
        while ($walk.Cursor.epoch -lt $pass) {
            $batch=Read-BloodBatch $walk
            $total+=$batch.targets
            Complete-BloodBatch $walk
        }
        $watch.Stop()
        if ($total -le 128MB) { throw 'Large data pass was too short' }
        $self=[Diagnostics.Process]::GetCurrentProcess()
        $measurement=[pscustomobject]@{pass=$pass;targets=$total;milliseconds=$watch.Elapsed.TotalMilliseconds
            host_peak_bytes=$self.PeakWorkingSet64; max_shard_bytes=4194304; queue=1}
        $measurement | Export-Csv "$dir/large.csv" -Append
        $measurement
    }
}
if ($Measure) {
    $device = if ($Gpu) { 'cuda' } else { 'cpu' }
    $meta = [ordered]@{
        source=git -C $root rev-parse HEAD; dirty=[bool](git -C $root status --porcelain)
        code_dirty=[bool](git -C $root status --porcelain -- '*.blood' '*.ps1')
        started_utc=[datetime]::UtcNow.ToString('o'); compiler=& "$root/.tools/bin/blood.exe" --version
        cpu=(Get-CimInstance Win32_Processor).Name.Trim(); backend=$device
        size='1x32';seed=42;workers=4;rate=0.002;context=128;rows=4;dtype='fp32'
        warmup=0;epochs=3;rounds=3;identity=$sidecar.cursor.identity;replay_max_abs_loss=$largest
        model_sha256=$final.model_sha256;replayed_sha256=$end.model_sha256
    }
    if ($Gpu) { $meta.gpu=nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total --format=csv,noheader }
    foreach ($round in 1..3) {
        $modes = if ($round -eq 2) { 'stream','resident' } else { 'resident','stream' }
        foreach ($mode in $modes) {
            if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
                throw 'Concurrent trainer'
            }
            $stream = Open-TestStream
            $proc = Start-TestWorker $stream
            try {
                $total=0
                $clock=[Diagnostics.Stopwatch]::StartNew()
                for ($i=0;$i -lt $packets.Count;$i++) {
                    $b = if ($mode -eq 'resident') { $packets[$i] } else { Read-BloodBatch $stream }
                    $result = Invoke-BloodBatch $proc $b
                    if ($result.step -ne ($i+1)) { throw 'Wrong step' }
                    if ($mode -eq 'stream') { Complete-BloodBatch $stream }
                    $total+=$result.targets
                }
                $clock.Stop()
                $proc.Refresh()
                $peak = $proc.PeakWorkingSet64
                $score = Invoke-BloodPacket $proc @{op='score';docs=@([IO.File]::ReadAllText("$dir/validation.txt"))}
                if (!$score.bits -or ![double]::IsFinite($score.bits)) { throw 'Missing score' }
                $row = [pscustomobject]@{device=$device;round=$round;mode=$mode;updates=$result.step;targets=$total
                    ms=$clock.Elapsed.TotalMilliseconds;targets_s=[math]::Round($total/$clock.Elapsed.TotalSeconds)
                    worker_peak_bytes=$peak;held_out_bits_per_byte=$score.bits;loss=$result.loss}
            } finally { Stop-BloodStreamWorker $proc }
            if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
                throw 'Concurrent trainer'
            }
            $row | Export-Csv "$dir/windows.csv" -Append
            "$device $mode $round $($row.targets_s) targets/s"
        }
    }
    $meta.finished_utc=[datetime]::UtcNow.ToString('o')
    $meta | ConvertTo-Json | Set-Content "$dir/run.json"
}
