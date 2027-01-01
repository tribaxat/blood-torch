#Requires -Version 7.4
# Default (non-accumulating) CUDA path of two revisions, compared byte for byte. Needs the GPU alone and, in each checkout,
# gpu/build.ps1 and runtime/build.ps1 -Gpu. The older checkout needs the dump-plans command of gpu/main.blood (copy the function;
# it reads only Plan, graph and Matmul, which both revisions share). Records raw files in a new folder below runs/.
#   -Before, -After   checkouts to compare (After defaults to this one)
#   -Repeat           ordinary steps per build and dtype, to show whether one build repeats itself bit for bit
param([Parameter(Mandatory)][string]$Before, [string]$After = (Split-Path -Parent $PSScriptRoot), [int]$Repeat = 3)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/default-identity-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$Before = (Resolve-Path $Before).Path; $After = (Resolve-Path $After).Path
foreach ($r in $Before,$After) { "$(Split-Path -Leaf $r) : $(git -C $r rev-parse HEAD) modified_tracked_files=$([bool](git -C $r status --porcelain -uno))" | Add-Content "$dir/revisions.txt" }

# 1. The generated modules: PTX and the cuBLAS command list of every default graph, each a separate file.
$old = $env:Path
$cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
$env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
$rows = @()
try {
    foreach ($size in 'small','medium','large') {
        foreach ($side in @(@('before',$Before),@('after',$After))) {
            New-Item -ItemType Directory -Force "$dir/plans/$($side[0])" | Out-Null
            & "$($side[1])/gpu/run.ps1" dump-plans $size "$dir/plans/$($side[0])"
            if ($LASTEXITCODE) { throw "dump-plans $size failed in $($side[1])" }
        }
    }
    foreach ($f in Get-ChildItem "$dir/plans/before") {
        $a = Get-FileHash $f.FullName; $b = Get-FileHash "$dir/plans/after/$($f.Name)"
        if ($f.Length -eq 0) { throw "Empty module $($f.Name)" }
        $rows += [pscustomobject]@{file=$f.Name;bytes=$f.Length;before_sha256=$a.Hash;after_sha256=$b.Hash;identical=($a.Hash -eq $b.Hash)}
    }
} catch { $env:Path = $old; throw }
if ($rows.Count -ne 36) { throw "Expected 36 modules, found $($rows.Count)" }
$rows | Export-Csv "$dir/modules.csv"
$same = @($rows | Where-Object identical).Count
Write-Host "modules: $same of $($rows.Count) byte-identical"

# 2. One ordinary step, default path, on the GPU.
$window = @(0..1031 | ForEach-Object { ($_*17+$_*$_+42)%61+64 })
function Step([string]$Exe,[string]$Label,[string]$Dtype) {
    $save = @{op='save';resume=$true;versioned=$true;path="$dir/$Label.btr"}
    $lines = @(@{size='1x32';seed=42;docs=@();workers=1;rows=8;dtype=$Dtype},@{op='step';windows=$window;rate=0.002;ema=0.25},$save |
        ForEach-Object { ConvertTo-Json -InputObject $_ -Compress })
    $out = @(($lines+'quit') | & $Exe)
    if ($LASTEXITCODE -or $out.Count -ne 3) { throw "Incomplete session $Label" }
    $reply = $out[1] | ConvertFrom-Json
    if ($reply.step -ne 1 -or ![double]::IsFinite($reply.loss) -or $reply.loss -le 0) { throw "Invalid step $Label" }
    $out[1] | Set-Content "$dir/$Label.reply.json"
    [pscustomobject]@{label=$Label;reply=$out[1];hash=(Get-FileHash $save.path).Hash;bytes=[IO.File]::ReadAllBytes($save.path)}
}
if (!('SnapshotDiff' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
public static class SnapshotDiff {
    public static double Max(byte[] a, byte[] b, int off, int count) {
        double worst=0;
        for(int i=0;i<count;i++) worst=Math.Max(worst,Math.Abs((double)BitConverter.ToSingle(a,off+4*i)-BitConverter.ToSingle(b,off+4*i)));
        return worst;
    }
}
'@
}
# Weights of the 1x32 model start after the 52-byte header (the layout that accumulate_in_place.ps1 reads).
function Weights($a,$b) { [SnapshotDiff]::Max($a.bytes,$b.bytes,52,20992) }
function Spread($set) { $w = 0.0; foreach ($x in $set) { foreach ($y in $set) { $w = [math]::Max($w,(Weights $x $y)) } }; $w }
function Differing($a,$b) { $n = 0; for ($i = 0; $i -lt $a.Length; $i++) { if ($a[$i] -ne $b[$i]) { $n++ } }; $n }
$steps = @()
foreach ($dtype in 'fp32','bf16','fp16') {
    $runs = @{}
    foreach ($side in @(@('before',$Before),@('after',$After))) {
        $runs[$side[0]] = 1..$Repeat | ForEach-Object { Step "$($side[1])/runs/bloodtorch-cuda.exe" "$dtype-$($side[0])-$_" $dtype }
    }
    $self = @{}
    foreach ($k in 'before','after') { $self[$k] = @($runs[$k] | Group-Object hash).Count -eq 1 }
    $first = $runs.before[0]; $other = $runs.after[0]
    $steps += [pscustomobject]@{dtype=$dtype;repeats=$Repeat
        before_distinct_snapshots=@($runs.before | Group-Object hash).Count;after_distinct_snapshots=@($runs.after | Group-Object hash).Count
        before_distinct_replies=@($runs.before | Group-Object reply).Count;after_distinct_replies=@($runs.after | Group-Object reply).Count
        snapshot_identical=($first.hash -eq $other.hash);reply_identical=($first.reply -eq $other.reply)
        differing_bytes=(Differing $first.bytes $other.bytes);snapshot_bytes=$first.bytes.Length
        weight_diff_before_vs_after=(Weights $first $other);weight_spread_before=(Spread $runs.before);weight_spread_after=(Spread $runs.after)}
}
$env:Path = $old
$steps | Export-Csv "$dir/steps.csv"
$steps | Format-Table | Out-String | Write-Host
if ($same -ne $rows.Count) { throw 'Generated modules differ' }
Write-Host 'Done. Read steps.csv: a build that differs from itself cannot show bit identity with a step.'
exit 0
