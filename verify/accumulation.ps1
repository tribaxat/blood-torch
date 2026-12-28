#Requires -Version 7.4
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/accumulate-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$device = if ($Gpu) { 'cuda' } else { 'cpu' }
$old = $env:Path
if ($Gpu) {
    $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
    $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
}
# Compare every little-endian FP32 scalar, without rounding JSON summaries.
if (!('SnapshotDiff' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
public static class SnapshotDiff {
    public static double Max(byte[] a, byte[] b, int off, int count) {
        double worst=0;
        for(int i=0;i<count;i++){
            double x=BitConverter.ToSingle(a,off+4*i);
            double y=BitConverter.ToSingle(b,off+4*i);
            if(!double.IsFinite(x)||!double.IsFinite(y)) throw new Exception("Nonfinite snapshot");
            worst=Math.Max(worst,Math.Abs(x-y));
        }
        return worst;
    }
}
'@
}
function Run-Worker([object[]]$Requests) {
    $lines = @($Requests | ForEach-Object { ConvertTo-Json -InputObject $_ -Compress })
    $out = @(($lines+'quit') | & "$root/runs/bloodtorch-$device.exe" | ConvertFrom-Json)
    if ($out.Count -ne $Requests.Count) { throw 'Incomplete accumulation run' }
    $out
}
$windows = @(0..515 | ForEach-Object { (($_*17+$_*$_+42)%61)+64 })
$mask = @(0..511 | ForEach-Object { [int]($_ -lt 384 -and $_%5 -ne 0) })
function Measure-Split([string]$Label,[int[]]$Chunks,[bool]$Masked) {
    $capacity = [int]($Chunks | Measure-Object -Maximum).Maximum
    $targets = if ($Masked) { [int]($mask | Measure-Object -Sum).Sum } else { 512 }
    $opening = @{size='1x32';seed=42;docs=@();workers=2;rows=$capacity;accumulate=$true}
    $save = @{op='save';resume=$true;versioned=$true;path="$dir/$Label.btr"}
    $start = @{op='begin';targets=$targets;rate=0.002;ema=0.25}
    $requests = @($opening,@{op='plan'})
    foreach ($iteration in 1,2) {
        $requests += $start
        $at = 0
        foreach ($rows in $Chunks) {
            $q = @{op='micro';windows=$windows[($at*129)..(($at+$rows)*129-1)]}
            if ($Masked) { $q.mask=$mask[($at*128)..(($at+$rows)*128-1)] }
            $requests += $q
            $at += $rows
        }
    }
    $requests += $save
    $out = Run-Worker $requests
    $last = $out[-2]
    if (!$last.committed -or $last.step -ne 2 -or $last.targets -ne $targets -or $last.chunks -ne $Chunks.Count -or
        ![double]::IsFinite($last.loss) -or ![double]::IsFinite($last.norm) -or $last.loss -le 0 -or $last.norm -le 0) {
        throw "Invalid commit $Label"
    }
    foreach ($i in 0,1) {
        $index = 2+$i*(1+$Chunks.Count)
        for ($n=0; $n -lt $Chunks.Count; $n++) {
            if ($out[$index+$n].step -ne $i) { throw "Early commit $Label" }
        }
    }
    [pscustomobject]@{label=$Label;bytes=[IO.File]::ReadAllBytes($save.path);result=$last;plan=$out[1]}
}
function Compare-Split($Full,$Split) {
    $a = $Full.bytes
    $b = $Split.bytes
    $n = 20992
    $off = 52+4*$n
    foreach ($data in $a,$b) {
        if ([Text.Encoding]::ASCII.GetString($data,0,4) -ne 'BTR3' -or [BitConverter]::ToUInt32($data,12) -ne 6 -or
            [BitConverter]::ToUInt64($data,$off) -ne 2 -or [BitConverter]::ToUInt64($data,$off+8) -ne 42 -or
            $data.Length -ne 68+16*$n) { throw 'Unexpected snapshot metadata' }
    }
    $dw = [SnapshotDiff]::Max($a,$b,52,$n)
    $dm = [SnapshotDiff]::Max($a,$b,$off+16,$n)
    $dv = [SnapshotDiff]::Max($a,$b,$off+16+4*$n,$n)
    $da = [SnapshotDiff]::Max($a,$b,$off+16+8*$n,$n)
    $dl = [math]::Abs($Full.result.loss-$Split.result.loss)
    $dn = [math]::Abs($Full.result.norm-$Split.result.norm)
    $row = [pscustomobject]@{device=$device;split=$Split.label;targets=$Split.result.targets;loss=$Split.result.loss
        norm=$Split.result.norm;loss_error=$dl;norm_error=$dn;weight_error=$dw;m_error=$dm;v_error=$dv;ema_error=$da
        full_workspace=$Full.plan.cuda.workspace;split_workspace=$Split.plan.cuda.workspace}
    $row | Export-Csv "$dir/parity.csv" -Append
    $row
    if ($dw -gt 0.0005 -or $da -gt 0.0005 -or $dm -gt 0.00001 -or $dv -gt 0.00001 -or
        $dl -gt 0.0001 -or $dn -gt 0.0005) { throw "Split mismatch $($Split.label)" }
}
try {
    foreach ($masked in $false,$true) {
        $full = Measure-Split "full-$masked" @(4) $masked
        Compare-Split $full (Measure-Split "equal-$masked" @(2,2) $masked)
        Compare-Split $full (Measure-Split "uneven-$masked" @(1,3) $masked)
        if (!$masked) {
            $standard = @{size='1x32';docs=@();seed=42;workers=2;rows=4}
            $single = @{op='step';windows=$windows;rate=0.002;ema=0.25}
            $checkpoint = @{op='save';path="$dir/single.btr";versioned=$true;resume=$true}
            $answers = Run-Worker @($standard,$single,$single,$checkpoint)
            $raw = [IO.File]::ReadAllBytes($checkpoint.path)
            if ($answers[2].step -ne 2 -or [math]::Abs($answers[2].loss-$full.result.loss) -gt 0.0001 -or
                [SnapshotDiff]::Max($full.bytes,$raw,52,20992) -gt 0.0005 -or
                [SnapshotDiff]::Max($full.bytes,$raw,(68+4*20992),(2*20992)) -gt 0.00001 -or
                [SnapshotDiff]::Max($full.bytes,$raw,(68+12*20992),20992) -gt 0.0005) {
                throw 'Accumulation differs from the ordinary 512-target path'
            }
        }
    }
    $open = @{size='1x32';docs=@();rows=2;accumulate=$true}
    $save = @{op='save';resume=$true;versioned=$true;path="$dir/before.btr"}
    $begin = @{op='begin';targets=512;rate=0.002}
    $chunk = @{op='micro';windows=$windows[0..257]}
    $after = $save.Clone()
    $after.path = "$dir/after.btr"
    $r = Run-Worker @($open,$save,@{op='begin';targets=512;rate=1e100},$begin,$chunk,
        @{op='save';path="$dir/forbidden.bt";versioned=$true},@{op='step'},@{op='cancel'},$after,
        $begin,$chunk,$chunk,@{op='restore';path=$save.path},$begin,$chunk,$chunk)
    if ($r[2].error -ne 'invalid_update' -or $r[4].remaining -ne 256 -or $r[5].error -ne 'update_pending' -or
        $r[6].error -ne 'update_pending' -or !$r[7].cancelled -or $r[12].step -ne 0 -or
        $r[11].step -ne 1 -or $r[15].step -ne 1 -or [math]::Abs($r[11].loss-$r[15].loss) -gt 0.0001 -or
        (Test-Path "$dir/forbidden.bt") -or (Get-FileHash $save.path).Hash -ne (Get-FileHash $after.path).Hash) {
        throw 'Cancellation, checkpoint boundary or replay failed'
    }
    Write-Output 'Cancellation, nonfinite rate refusal, save boundary and restore passed.'
} finally { $env:Path = $old }
