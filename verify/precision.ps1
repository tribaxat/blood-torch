#Requires -Version 7.4
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/precision-check-$([guid]::NewGuid().ToString('N'))").FullName
$old = $env:Path
$cpu = "$root/runs/bloodtorch-cpu.exe"
$worker = "$root/runs/bloodtorch-cuda.exe"
function Invoke-Session([object[]]$Queries) {
    $lines = $Queries | ForEach-Object { ConvertTo-Json -Compress -InputObject $_ }
    $out = @((@($lines)+'quit') | & $worker | ConvertFrom-Json)
    if ($LASTEXITCODE -or $out.Count -ne $Queries.Count) { throw 'Incomplete CUDA precision session' }
    $out
}
function Assert-Refused($exe,[string]$mode,[long]$scale) {
    $q = @{size='1x32';docs=@();dtype=$mode;loss_scale=$scale} | ConvertTo-Json -Compress
    $message = $q,'quit' | & $exe 2>&1 | Out-String
    if (!$LASTEXITCODE -or $message -notlike '*loss_scale*') { throw "Accepted $mode scale $scale" }
}
foreach ($dtype in 'bf16','fp16','fp64') { Assert-Refused $cpu $dtype 1 }
$control = '{"size":"1x32","docs":[]}',"quit" | & $cpu | ConvertFrom-Json
if ($LASTEXITCODE -or $control.dtype -ne 'fp32') { throw 'Missing FP32 default' }
if (!$Gpu) { return }
try {
    $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
    $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
    Assert-Refused $worker bf16 128
    Assert-Refused $worker fp16 3
    Assert-Refused $worker fp16 0
    Assert-Refused $worker fp16 2147483648
    & "$root/gpu/run.ps1" check-underflow
    $window = @(0..128 | ForEach-Object { ($_*17+$_*$_+42)%61+64 })
    $step = @{op='step';windows=$window;rate=0.002}
    $begin = @{op='begin';targets=256;rate=0.002;ema=0.25}
    $part = @{op='micro';windows=$window}
    foreach ($mode in 'fp32','bf16','fp16') {
        $expected = if ($mode -eq 'fp32') { 0 } else { 12 }
        $open = @{size='1x32';seed=42;docs=@('A blue kite. '*50);rows=1;workers=1;dtype=$mode;accumulate=$true}
        $path = "$dir/$mode.btr"
        $save = @{op='save';path=$path;resume=$true;versioned=$true}
        $r = Invoke-Session @($open,$begin,$part,$part,$save,$step,@{op='context';context=160;rows=1},@{op='step'})
        $resume = $open.Clone()
        $resume.base = $path
        $resume.resume = $true
        $again = Invoke-Session @($resume,$step)
        $plain = $open.Clone()
        $plain.accumulate = $false
        $full = Invoke-Session @($plain,$step,$step)
        if ($r[0].dtype -ne $mode -or $r[0].storage -ne 'fp32' -or $r[2].step -ne 0 -or $r[2].committed -or
            !$r[3].committed -or $r[3].step -ne 1 -or $r[3].mma_products -ne $expected -or
            $again[1].step -ne 2 -or $r[7].step -ne 3 -or $r[7].mma_products -ne $expected -or
            [math]::Abs($r[5].loss-$again[1].loss) -ge 0.0001 -or
            [math]::Abs($r[3].loss-$full[1].loss) -ge 0.0001 -or
            [math]::Abs($r[5].loss-$full[2].loss) -ge 0.001) { throw "Restart or accumulation failed for $mode" }
        Write-Output "$mode size=1x32 rows=1 context=128 scale=$($r[0].loss_scale) mma=$($r[3].mma_products) two_chunks=$($r[3].loss) single=$($full[1].loss) next=$($r[5].loss) replay=$($again[1].loss) single_next=$($full[2].loss)"
    }
    # Force overflow both with a random draw and a partial explicit update.
    # The saved file includes weights, moments, RNG, EMA (when present) and step.
    $open.loss_scale = 1073741824
    $open.base = "$dir/fp16.btr"
    $open.resume = $true
    $a = @{op='save';path="$dir/a.btr";resume=$true;versioned=$true}
    $b = @{op='save';path="$dir/b.btr";resume=$true;versioned=$true}
    $r = Invoke-Session @($open,$a,@{op='step';ema=0.3},$begin,$part,$b)
    foreach ($i in 2,4) {
        if ($r[$i].step -ne 1 -or !$r[$i].skipped -or $r[$i].error -ne 'nonfinite_update') { throw 'Unsafe commit' }
    }
    $hash = (Get-FileHash $a.path).Hash
    if ($hash -ne (Get-FileHash $b.path).Hash -or $hash -ne (Get-FileHash $open.base).Hash) { throw 'Overflow changed checkpoint' }
    Write-Output "fp16 size=1x32 rows=1 context=128 scale=1073741824 skipped=2 step=1 unchanged_sha256=$hash"
} finally { $env:Path=$old }
