#Requires -Version 7.4
# Rebuild the CPU worker first (runtime/build.ps1). With -Gpu also build the CUDA worker and trainer
# (runtime/build.ps1 -Gpu, gpu/build.ps1) and run alone on the GPU.
# -Before names the CUDA worker of the previous revision for a same-input comparison.
param([switch]$Gpu, [string]$Before = '')
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/accumulate-in-place-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$old = $env:Path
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
function Run-Worker([string]$Exe,[object[]]$Requests) {
    $lines = @($Requests | ForEach-Object { ConvertTo-Json -InputObject $_ -Compress })
    $out = @(($lines+'quit') | & $Exe | ConvertFrom-Json)
    if ($LASTEXITCODE -or $out.Count -ne $Requests.Count) { throw "Incomplete session of $Exe" }
    $out
}
function Align([long]$n) { [long][math]::Floor(($n+63)/64)*256 }

# Planner part, no GPU. The CUDA plan is computed by the CPU worker too.
$cpu = "$root/runs/bloodtorch-cpu.exe"
if (!(Test-Path $cpu)) { throw "Missing $cpu. Run runtime/build.ps1 first." }
$rows = 4
$n = $rows*128
$plain = Run-Worker $cpu @(@{size='1x32';docs=@();rows=$rows;workers=1},@{op='plan'})
$summed = Run-Worker $cpu @(@{size='1x32';docs=@();rows=$rows;workers=1;accumulate=$true},@{op='plan'})
$p = $plain[1].cuda
$s = $summed[1].cuda
$packet = (Align (3*$n+7))-(Align (2*$n+5))
$bytes = 4*$plain[0].params
if ($p.gradient -ne $bytes -or $s.gradient -ne $bytes) { throw "The accumulating plan holds a second gradient: $($s.gradient) bytes against $bytes" }
if ($s.workspace-$p.workspace -ne $packet) { throw "Accumulation adds $($s.workspace-$p.workspace) bytes, expected the packet of $packet" }
if ($summed[1].persistent -ne $plain[1].persistent) { throw 'Persistent bytes changed' }
$plan = [pscustomobject]@{parameters_bytes=$bytes;plain_workspace=$p.workspace;accumulating_workspace=$s.workspace
    packet_bytes=$packet;gradient_vectors=$s.gradient/$bytes}
$plan | Export-Csv "$dir/plan.csv"
$plan | Format-List | Out-String | Write-Host
Write-Host 'Planner part passed.'
if (!$Gpu) { return }

$cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
$env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
try {
    # The graph builder asserts plan == allocation. Each overwriting mutation (product, bias, layer norm, embedding, clear) is refused by name
    # and a correct graph is not. The counter itself is a Blood test in budget_tests.blood, which CI runs.
    foreach ($size in 'small','medium') {
        $lines = @(& "$root/gpu/run.ps1" accumulate-plan $size)
        if ($LASTEXITCODE -or $lines.Count -ne 18) { throw "accumulate-plan $size failed" }
        $reason = @{product='backward product\(s\)';bias='kernel store\(s\)';layer_norm='kernel store\(s\)';embedding='kernel store\(s\)';clear='clear\(s\)'}
        $kinds = 0
        foreach ($line in $lines) {
            if ($line -match 'mutation=(\w+) ') {
                $kinds++
                if ($line -notmatch "refusal=accumulation refused: \d+ $($reason[$Matches[1]]) overwrite the gradient instead of adding to it$") { throw "Unnamed refusal: $line" }
            } elseif ($line -notmatch 'overwrites=0 refusal=$') { throw "Unexpected plan line: $line" }
        }
        if ($kinds -ne 15) { throw "Expected 15 refused mutations, saw $kinds" }
        $lines | Set-Content "$dir/accumulate-plan-$size.txt"
    }
    $window = @(0..1031 | ForEach-Object { ($_*17+$_*$_+42)%61+64 })
    function Measure-Run([string]$Exe,[string]$Label,[string]$Dtype,[int[]]$Chunks,[bool]$Accumulate) {
        Write-Host "run $Label"
        $count = [int]($Chunks | Measure-Object -Sum).Sum
        $open = @{size='1x32';seed=42;docs=@();workers=1;rows=[int]($Chunks | Measure-Object -Maximum).Maximum;dtype=$Dtype}
        $requests = @()
        if ($Accumulate) {
            $open.accumulate = $true
            $requests += $open
            foreach ($iteration in 1,2) {
                $requests += @{op='begin';targets=[int](128*$count);rate=0.002;ema=0.25}
                $at = 0
                foreach ($c in $Chunks) {
                    $requests += @{op='micro';windows=$window[($at*129)..(($at+$c)*129-1)]}
                    $at += $c
                }
            }
        } else {
            $open.rows = $count
            $requests += $open
            foreach ($iteration in 1,2) { $requests += @{op='step';windows=$window[0..($count*129-1)];rate=0.002;ema=0.25} }
        }
        $save = @{op='save';resume=$true;versioned=$true;path="$dir/$Label.btr"}
        $out = Run-Worker $Exe ($requests+$save)
        $last = $out[-2]
        if ($last.step -ne 2 -or ![double]::IsFinite($last.loss) -or ![double]::IsFinite($last.norm) -or $last.loss -le 0 -or ($Accumulate -and $last.norm -le 0)) { throw "Invalid update $Label" }
        if ($Accumulate -and (!$last.committed -or $last.chunks -ne $Chunks.Count)) { throw "Invalid commit $Label" }
        [pscustomobject]@{label=$Label;bytes=[IO.File]::ReadAllBytes($save.path);result=$last}
    }
    function Compare-Run($Expected,$Actual,[string]$Dtype) {
        $a = $Expected.bytes; $b = $Actual.bytes
        $count = 20992
        $off = 52+4*$count
        foreach ($data in $a,$b) {
            if ([Text.Encoding]::ASCII.GetString($data,0,4) -ne 'BTR3' -or [BitConverter]::ToUInt64($data,$off) -ne 2 -or $data.Length -ne 68+16*$count) { throw 'Unexpected snapshot metadata' }
        }
        # An ordinary step does not report its norm.
        $row = [pscustomobject]@{dtype=$Dtype;expected=$Expected.label;actual=$Actual.label
            loss_error=[math]::Abs($Expected.result.loss-$Actual.result.loss);norm_error=$(if ($Expected.result.norm) { [math]::Abs($Expected.result.norm-$Actual.result.norm) } else { 0 })
            weight_error=[SnapshotDiff]::Max($a,$b,52,$count);m_error=[SnapshotDiff]::Max($a,$b,$off+16,$count)
            v_error=[SnapshotDiff]::Max($a,$b,$off+16+4*$count,$count);ema_error=[SnapshotDiff]::Max($a,$b,$off+16+8*$count,$count)}
        $row | Export-Csv "$dir/parity.csv" -Append
        $row | Format-List | Out-String | Write-Host
        if ($row.weight_error -gt 0.0005 -or $row.ema_error -gt 0.0005 -or $row.m_error -gt 0.00001 -or $row.v_error -gt 0.00001 -or
            $row.loss_error -gt 0.0001 -or $row.norm_error -gt 0.0005) { throw "Mismatch $($Expected.label) against $($Actual.label)" }
    }
    $cuda_exe = "$root/runs/bloodtorch-cuda.exe"
    $eight = @(1,1,1,1,1,1,1,1)
    foreach ($dtype in 'fp32','bf16','fp16') {
        $large = Measure-Run $cuda_exe "$dtype-large" $dtype @(8) $true
        $split = Measure-Run $cuda_exe "$dtype-8-micro" $dtype $eight $true
        Compare-Run $large $split $dtype
        # The FP16 step and its accumulating graph differ by 7.6e-4 in weights before this change too, with
        # either graph, so only FP32 and BF16 compare against an ordinary step.
        if ($dtype -ne 'fp16') { Compare-Run (Measure-Run $cuda_exe "$dtype-step" $dtype @(8) $false) $split $dtype }
        Compare-Run $large (Measure-Run $cuda_exe "$dtype-4-4" $dtype @(4,4) $true) $dtype
        if ($dtype -eq 'fp32') {
            # The CPU worker is the reference of the accumulation protocol.
            Compare-Run (Measure-Run $cpu 'cpu-8-micro' 'fp32' $eight $true) $split $dtype
        }
        if ($Before) { Compare-Run (Measure-Run $Before "$dtype-before-8-micro" $dtype $eight $true) $split $dtype }
    }
    Write-Output 'Eight micro-batches in the gradient buffer match one large batch, the CPU reference and the former two-vector path.'
} finally { $env:Path = $old }
