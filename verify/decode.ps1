#Requires -Version 7.4
# GPU opt-in only. Run after runtime/build.ps1 -Gpu on an idle host.
param([switch]$Measure)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root=Split-Path -Parent $PSScriptRoot
$dir=(New-Item -ItemType Directory "$root/runs/decoder-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$cuda=if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
function Start-Decoder($Model) {
    $start=[Diagnostics.ProcessStartInfo]::new("$root/runs/bloodtorch-cuda.exe")
    $start.UseShellExecute=$false
    $start.CreateNoWindow=$true
    $start.RedirectStandardInput=$true
    $start.RedirectStandardOutput=$true
    $start.StandardInputEncoding=[Text.UTF8Encoding]::new($false)
    $start.StandardOutputEncoding=[Text.UTF8Encoding]::new($false)
    $start.Environment['PATH']="$cuda\bin\x86_64;$cuda\bin;$env:Path"
    $start.Environment['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    $start.Environment['CUDA_VISIBLE_DEVICES']='0'
    $proc=[Diagnostics.Process]::Start($start)
    $null=Receive-Packet $Model
    $proc
}
function Receive-Packet($Request) {
    $proc.StandardInput.WriteLine(($Request | ConvertTo-Json -Compress))
    $line=$proc.StandardOutput.ReadLineAsync().WaitAsync([timespan]::FromSeconds(45)).GetAwaiter().GetResult()
    if (!$line) {throw 'Worker did not reply'}
    $line | ConvertFrom-Json
}
function Stop-Decoder {
    try {
        if (!$proc.HasExited) { $proc.StandardInput.WriteLine('quit') }
        if (!$proc.WaitForExit(15000) -or $proc.ExitCode) {throw 'CUDA worker failed'}
    } finally {
        if (!$proc.HasExited) { $proc.Kill($true) }
        $proc.Dispose()
    }
}
function Compare-Logits([int[]]$Ids,$Cached) {
    $cpu=Receive-Packet @{op='logits';ids=$Ids}
    if ($cpu.logits.Count -ne 257 -or $Cached.logits.Count -ne 257 -or $Cached.backend -ne 'cuda') { throw 'Missing logits' }
    $best=0
    $worst=0.0
    for ($k=0;$k -lt 257;$k++) {
        $errorValue=[math]::Abs($cpu.logits[$k]-$Cached.logits[$k])
        if (![double]::IsFinite($errorValue) -or $errorValue -gt 0.0001) {throw "Logit error $errorValue at $k"}
        $worst=[math]::Max($worst,$errorValue)
        if ($cpu.logits[$k] -gt $cpu.logits[$best]) {$best=$k}
    }
    if ($Cached.token -ne $best) { throw 'Greedy mismatch' }
    $worst
}
$open=@{size='small';context=128;rows=1;docs=@('A red kite. '*50);seed=42}
$prompt='The kite'
$prefill=@{op='prefill';prompt=$prompt;logits=$true}
$next=@{op='decode';token=65;logits=$true}
$proc=Start-Decoder $open
try {
    $before=Receive-Packet $prefill
    $null=Receive-Packet @{op='save';path="$dir/base.btr";resume=$true;versioned=$true}
    $control=Receive-Packet $next
    $null=Receive-Packet $prefill
    $refused=Receive-Packet @{op='restore';path="$dir/missing.btr"}
    $continued=Receive-Packet $next
    if ($refused.error -ne 'invalid_snapshot' -or $control.logits.Count -ne 257 -or
        $continued.backend -ne 'cuda' -or $continued.length -ne $control.length -or
        $continued.token -ne $control.token -or ($continued.logits -join ',') -ne ($control.logits -join ',')) {
        throw 'Refused restore changed the cached continuation'
    }
    Write-Output 'Refused restore preserves the cached continuation and all 257 logits'
    $step=Receive-Packet @{op='step';rate=0.002}
    if ($step.step -ne 1 -or (Receive-Packet $next).error -ne 'prefill_required') {throw 'Stale training cache'}
    $errors=@()
    foreach ($text in 'Z','Another story',('a'*126),('b'*127),('c'*130)) {
        $ids=@(256)+@([Text.Encoding]::ASCII.GetBytes($text))
        $ids=@($ids | Select-Object -Last 128)
        $reply=Receive-Packet @{op='prefill';prompt=$text;logits=$true}
        $errors+=Compare-Logits $ids $reply
        foreach ($token in 83,84,36) {
            $ids=@(($ids+@($token)) | Select-Object -Last 128)
            $reply=Receive-Packet @{op='decode';token=$token;logits=$true}
            $errors+=Compare-Logits $ids $reply
        }
    }
    $a=Receive-Packet @{op='generate';prompt=$prompt;temperature=0;length=16;cuda=$true}
    $b=Receive-Packet @{op='generate';prompt=$prompt;temperature=0;length=16}
    if ($a.backend -ne 'cuda' -or $a.text -cne $b.text) {throw 'Generated output differs'}
    $q=@{op='score';docs=@('The kite is home. '*10)}
    $cpu=Receive-Packet $q
    $q.cuda=$true
    $gpu=Receive-Packet $q
    if ($gpu.backend -ne 'cuda' -or $cpu.tokens -ne $gpu.tokens -or [math]::Abs($cpu.bits-$gpu.bits) -gt 0.0001) {
        throw 'Cached held-out score differs'
    }
    $null=Receive-Packet $prefill
    $restore=Receive-Packet @{op='restore';path="$dir/base.btr"}
    if ($restore.step -ne 0 -or (Receive-Packet $next).error -ne 'prefill_required') {throw 'Stale restore cache'}
    $again=Receive-Packet $prefill
    if (($before.logits -join ',') -ne ($again.logits -join ',')) {throw 'Reload changed logits'}
    foreach ($change in @{op='context';context=256;rows=1},@{op='clear_adapter'},@{op='reset'}) {
        $null=Receive-Packet $prefill
        $null=Receive-Packet $change
        if ((Receive-Packet $next).error -ne 'prefill_required') { throw "Stale cache after $($change.op)" }
    }
    $report=[ordered]@{revision=git -C $root rev-parse HEAD;gpu=nvidia-smi -i 0 --query-gpu=name,driver_version --format=csv,noheader
        cpu=(Get-CimInstance Win32_Processor).Name.Trim();blood=& "$root/.tools/bin/blood.exe" --version
        model='small';seed=42;context=128;dtype='FP32';logit_errors=$errors;generated=$a.text
        cpu_bits=$cpu.bits;gpu_bits=$gpu.bits;score_targets=$gpu.tokens;cache_bytes=$gpu.cache_bytes;arena_bytes=$gpu.arena_bytes}
    $report | ConvertTo-Json | Set-Content "$dir/parity.json"
    "max_error=$(($errors|Measure-Object -Maximum).Maximum) cpu_bits=$($cpu.bits) gpu_bits=$($gpu.bits)"
} finally {Stop-Decoder}
$proc=Start-Decoder @{size='small';memory=$true;docs=@()}
try {
    if ((Receive-Packet $prefill).error -ne 'unsupported_cache' -or !(Receive-Packet $q).bits) {throw 'Missing CPU fallback'}
} finally {Stop-Decoder}
$plan = & "$root/bloodtorch.exe" plan small 1 128 257 8 | ConvertFrom-Json
$proc=Start-Decoder @{size='small';rows=1;docs=@();device_budget_bytes=$plan.plan.cuda.workspace}
try {
    if ((Receive-Packet $prefill).error -ne 'unsupported_cache' -or !(Receive-Packet $q).bits) {throw 'Budget fallback failed'}
} finally {Stop-Decoder}
if ($Measure) {
    foreach ($round in 1..3) {
        if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
            throw 'Concurrent trainer'
        }
        $proc=Start-Decoder $open
        try {
            foreach ($phase in 'cold','warm') {
                $clock=[Diagnostics.Stopwatch]::StartNew()
                $r=Receive-Packet @{op='prefill';prompt=$prompt}
                $clock.Stop()
                $first=$clock.Elapsed.TotalMilliseconds
                $token=$r.token
                $upload=0
                $download=0
                $clock.Restart()
                foreach ($i in 1..32) {
                    $result=Receive-Packet @{op='decode';token=$token}
                    $token=$result.token
                    $upload+=$result.upload_bytes
                    $download+=$result.download_bytes
                }
                $clock.Stop()
                if ($r.replays -ne 9 -or $result.length -ne 41 -or $upload -ne 384 -or $download -ne 256) {throw 'Bad transfer accounting'}
                [pscustomobject]@{round=$round;phase=$phase;prefill_tokens=$r.replays;first_token_ms=$first
                    prefill_upload_bytes=$r.upload_bytes;prefill_download_bytes=$r.download_bytes;device_copy_bytes=$r.device_copy_bytes
                    decode_ms=$clock.Elapsed.TotalMilliseconds;tokens_per_second=32/$clock.Elapsed.TotalSeconds
                    decode_upload_bytes=$upload;decode_download_bytes=$download;cache_bytes=$r.cache_bytes;arena_bytes=$r.arena_bytes} |
                    Export-Csv "$dir/windows.csv" -Append
            }
        } finally {Stop-Decoder}
    }
    Import-Csv "$dir/windows.csv" | Format-Table round,phase,first_token_ms,tokens_per_second
}
