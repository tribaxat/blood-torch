#Requires -Version 7.4
# Generated documents only. -Large writes >521 MB under runs and is opt-in.
param([switch]$Gpu, [switch]$Large)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/snapshots-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$worker = "$root/runs/bloodtorch-cpu.exe"
$docs = @('A little tree. '*64)
function Invoke-Session([object[]]$Requests, [switch]$Reject) {
    $lines = $Requests | ForEach-Object { ConvertTo-Json -Compress -InputObject $_ }
    $output = (@($lines)+'quit') | & $worker 2> "$dir/last-stderr.log"
    $code = $LASTEXITCODE
    if ($Reject) {
        if (!$code) { throw 'Expected a rejected session' }
        return
    }
    if ($code -or @($output).Count -ne $Requests.Count) {
        throw "Snapshot session failed ($code) $(Get-Content "$dir/last-stderr.log")"
    }
    $output | ConvertFrom-Json
}
# Hashes generated with the unmodified published v0.3.1 CPU worker.
$legacy = [ordered]@{
    BT01='6AA37E617B96008AA56829175C4B9CA09A26819D0C2E073DEDDC27C2DFD569FD'
    BT02='3791E9326A9FB0689F301C091BB5D11B9F731F5DEFE3576739865A064D6B7B3E'
    BTR1='9F7C8F8EEC45355C02BFBADC7B039D1BAF2E65F3F34B85E5F6F5E4549B8F262B'
    BTR2='DB17690C64615A8FE0D31B46D514E4B15D87307CA726C661C410DC6DE3ED15EC'
}
foreach ($kind in $legacy.Keys) {
    $open = @{docs=$docs;seed=42;memory=($kind -ne 'BT01');merges=$(if ($kind -eq 'BT01'){0}else{8})}
    $step = @{op='step';rate=0.002;ema=$(if ($kind -eq 'BTR2'){0.9}else{0.0})}
    $save = @{op='save';path="$dir/$kind.bin";resume=$kind.StartsWith('BTR')}
    $null = Invoke-Session @($open,$step,$save)
    if ((Get-FileHash $save.path).Hash -ne $legacy[$kind]) { throw "Legacy bytes changed for $kind" }
    $loaded = Invoke-Session @(@{docs=$docs;base=$save.path;resume=$save.resume})
    if ($loaded.step -ne [int]$save.resume) { throw "Legacy read failed $kind" }
    Write-Output "$kind v0.3.1 hash and reload verified"
}
function Test-Restart([string]$Name) {
    $open = @{docs=$docs;seed=42;size='1x32';memory=$true;merges=8;context=256;workers=4}
    $step = @{op='step';rate=0.002;ema=0.8}
    $score = @{op='score';docs=@('The little tree.')}
    $a = @{op='save';path="$dir/$Name.btr";resume=$true;versioned=$true}
    $b = @{op='save';path="$dir/$Name.bt";versioned=$true}
    $end = @{op='save';path="$dir/$Name-end.btr";resume=$true;versioned=$true}
    $first = Invoke-Session @($open,$step,$a,$b,$score,$step,$end)
    $again = @{docs=$docs;base=$a.path;resume=$true;context=256;workers=4}
    $end2 = $end.Clone()
    $end2.path = "$dir/$Name-end2.btr"
    $restored = Invoke-Session @($again,$step,$end2)
    $test = Invoke-Session @(@{docs=@();base=$b.path},$score)
    if ($restored[0].step -ne 1 -or $restored[1].step -ne 2 -or $test[1].bits -ne $first[4].bits -or
        ![double]::IsFinite($restored[1].loss) -or [math]::Abs($restored[1].loss-$first[5].loss) -gt 0.0001) {
        throw 'Prediction or next update mismatch'
    }
    if ($Name -eq 'cpu' -and ($restored[1].loss -ne $first[5].loss -or
        (Get-FileHash $end.path).Hash -ne (Get-FileHash $end2.path).Hash)) { throw 'CPU snapshot replay changed' }
    Write-Output "$Name step2=$($first[5].loss) replay=$($restored[1].loss) bits/byte=$($test[1].bits)"
    $bad = @{op='restore';path=$a.path}
    $mismatch = $open.Clone()
    $mismatch.context = 128
    $other = Invoke-Session @($mismatch,$bad,$step)
    if ($other[1].error -ne 'invalid_snapshot' -or $other[2].step -ne 1) { throw 'Context refusal failed' }
    $mismatch.context = 256
    $mismatch.size = '2x32'
    $other = Invoke-Session @($mismatch,$bad,$step)
    if ($other[1].error -ne 'snapshot_shape' -or $other[2].step -ne 1) { throw 'Depth refusal failed' }
    $before = (Get-FileHash $a.path).Hash
    $kept = Invoke-Session @($open,$a,$step)
    if ($kept[1].error -ne 'path_exists' -or $kept[2].step -ne 1) { throw 'Existing file refusal failed' }
    if ($before -ne (Get-FileHash $a.path).Hash) { throw 'Existing file damaged' }
    $tiny = $open.Clone()
    $tiny.snapshot_budget_bytes = 20
    # A 48-byte header (default rows), 8 merges and two counters, with three vectors before any step and four after the average.
    $params = [uint64]$first[0].params
    if ((Get-Item $a.path).Length -ne 48+8*8+16+16*$params) { throw "Unexpected length of $($a.path)" }
    $bytes = 48+8*8+16+12*$params
    $a.path = "$dir/$Name-denied.btr"
    $kept = Invoke-Session @($tiny,$a,$step)
    if ($kept[1].error -ne 'snapshot_budget' -or $kept[2].step -ne 1) { throw 'Budget refusal failed' }
    if ([uint64]$kept[1].bytes -ne $bytes -or [uint64]$kept[1].limit -ne 20) { throw "Budget refusal named $($kept[1].bytes) and $($kept[1].limit), expected $bytes and 20" }
    if (Test-Path $a.path) { throw 'Budget refusal left an output' }
}
Test-Restart cpu
# The space reservation of every save (runtime/snapshot_file.blood) on this volume, in a package whose tests may use files.
$suite = (New-Item -ItemType Directory "$dir/reserve").FullName
'Package { name: "bloodtorch", test_caps: [.Fs] }' | Set-Content "$suite/package.blood" -Encoding ascii
Copy-Item "$root/runtime/snapshot_file.blood","$root/runtime/snapshot_file_tests.blood" $suite
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB,$env:BLOOD_NO_VERDICT_CACHE
Push-Location $suite
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:Path"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    # A cached verdict would not show that the tests ran on this volume.
    $env:BLOOD_NO_VERDICT_CACHE = '1'
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    $tests = @(& "$root/.tools/bin/blood.exe" test 2>&1)
    if ($LASTEXITCODE) { throw "Reservation tests failed: $($tests -join '; ')" }
    if ($tests[-1] -notmatch 'executed=2 passed=2 failed=0') { throw "Reservation tests did not both run: $($tests[-1])" }
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB,$env:BLOOD_NO_VERDICT_CACHE = $old
}
Write-Output "Reservation: $(($tests | Select-Object -Last 1))"
if ($Large) {
    $limit = 560000000
    $largeConfig = @{docs=$docs;size='10x608';workers=1;seed=42;snapshot_budget_bytes=$limit}
    $save = @{op='save';resume=$true;versioned=$true;path="$dir/large.btr"}
    $info = Invoke-Session @($largeConfig,$save)
    $file = Get-Item $save.path
    if ($file.Length -le 521000000 -or $file.Length -ne 64+12*$info[0].params) { throw 'Unexpected large file length' }
    $reopen = @{docs=$docs;base=$save.path;resume=$true;workers=1}
    Invoke-Session @($reopen) -Reject
    $reopen.snapshot_budget_bytes = $limit
    $loaded = Invoke-Session @($reopen)
    if ($loaded.params -ne $info[0].params -or $loaded.step -ne 0) { throw 'Large read failed' }
    $good = (Get-FileHash $file.FullName).Hash
    Write-Output "Large parameters=$($loaded.params) bytes=$($file.Length) sha256=$good"

    # Interrupt only our disposable writer after staging has actually begun.
    $start = [Diagnostics.ProcessStartInfo]::new($worker)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $proc = [Diagnostics.Process]::Start($start)
    try {
        $proc.StandardInput.WriteLine(($reopen | ConvertTo-Json -Compress))
        $reply = $proc.StandardOutput.ReadLineAsync().WaitAsync([timespan]::FromSeconds(90)).GetAwaiter().GetResult() | ConvertFrom-Json
        if ($reply.params -ne $loaded.params) { throw 'Could not stage interruption' }
        $save.path = "$dir/interrupted.btr"
        $proc.StandardInput.WriteLine(($save | ConvertTo-Json -Compress))
        $clock = [Diagnostics.Stopwatch]::StartNew()
        do {
            $partial = Get-ChildItem -LiteralPath $dir -Filter 'interrupted.btr.*.tmp' -File
            if ($proc.HasExited -or $clock.Elapsed.TotalSeconds -gt 30) { throw 'Staging not observed' }
            # NTFS directory listings may show zero length until close.
            if ($partial) { break }
            Start-Sleep -Milliseconds 5
        } while ($true)
        Start-Sleep -Milliseconds 30
        $proc.Kill($true)
        if (!$proc.WaitForExit(10000)) { throw 'Writer did not exit' }
        $partial.Refresh()
        # The writer reserves the whole file before its first byte, so the unreferenced temporary file has the final length.
        # Its magic is written last, so the interrupted file starts with four zero bytes and no reader accepts it.
        $head = [byte[]]::new(4)
        $stream = [IO.File]::OpenRead($partial.FullName)
        try { $null = $stream.Read($head,0,4) } finally { $stream.Dispose() }
        if ($head[0] -or $head[1] -or $head[2] -or $head[3]) { throw "Interrupted file starts with $($head -join ',')" }
        if (!$partial.Exists -or $partial.Length -ne $file.Length -or (Test-Path $save.path) -or
            (Get-FileHash $file.FullName).Hash -ne $good) { throw 'Interrupted save damaged a checkpoint' }
        Write-Output "Interrupted while staging into $($partial.Length) reserved bytes. No final file, previous file unchanged."
    } finally {
        if (!$proc.HasExited) { $proc.Kill($true) }
        $proc.Dispose()
    }
}
if ($Gpu) {
    $old = $env:Path
    try {
        $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
        $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
        $worker = "$root/runs/bloodtorch-cuda.exe"
        Test-Restart cuda
    } finally { $env:Path = $old }
}
$path = "$dir/custom.bt"
& "$root/bloodtorch.exe" train-v3 1x32 1 $path 42
if ($LASTEXITCODE) { throw 'Custom CLI training failed' }
& "$root/bloodtorch.exe" score $path
if ($LASTEXITCODE) { throw 'Custom CLI reload failed' }
