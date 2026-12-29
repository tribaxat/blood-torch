#Requires -Version 7.4
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/batches-$([guid]::NewGuid().ToString('N'))").FullName
$device = if ($Gpu) { 'cuda' } else { 'cpu' }
$docs = @('A red kite over a green hill. '*64)
$open = @{size='1x32';rows=3;context=128;docs=$docs;seed=42;workers=4}
$save = @{op='save';resume=$true;versioned=$true;path="$dir/original.btr"}
$copy = $save.Clone()
$copy.path = "$dir/copy.btr"
$step = @{op='step';rate=0.002}
$windows = @(0..770 | ForEach-Object { $_%257 })
$queries = @(
    $open
    @{op='step';windows=@(1,2,3)}
    @{op='step';windows=@()}
    @{op='step';offsets=@(1)}
    $step
    $save
    @{op='context';rows=0;context=256}
    @{op='context';rows=3;context=256}
    @{op='restore';path=$save.path}
    @{op='score';docs=@('a'*257)}
    @{op='generate';prompt='abc'*70;temperature=0;length=1}
    @{op='plan';teacher=$true}
    @{op='context';rows=3;context=128}
    $copy
    @{op='context';rows=3;context=256}
    @{op='step';windows=$windows}
    @{op='save';versioned=$true;path="$dir/teacher.bt"}
    @{op='teacher';path="$dir/teacher.bt";docs=$docs}
    @{op='fit';steps=4;rate=0.002}
    @{op='context';context=512}
    $step
)
function Invoke-Worker([object[]]$Requests) {
    $lines = $Requests | ForEach-Object { ConvertTo-Json -Compress -InputObject $_ }
    $answers = @((@($lines)+'quit') | & "$root/runs/bloodtorch-$device.exe" | ConvertFrom-Json)
    if ($answers.Count -ne $Requests.Count) { throw 'Incomplete worker replies' }
    $answers
}
$old = $env:Path
try {
    if ($Gpu) {
        $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
        $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
    }
    $r = Invoke-Worker $queries
    if ($r[0].rows -ne 3 -or $r[0].targets -ne 384 -or $r[1].error -ne 'invalid_windows' -or
        $r[2].error -ne 'invalid_windows' -or $r[3].error -ne 'invalid_offsets' -or
        $r[4].step -ne 1 -or $r[4].targets -ne 384 -or $r[4].rows.Count -ne 3) { throw 'Invalid packet handling' }
    if ($r[6].error -ne 'unsupported_rows' -or $r[7] -ne 256 -or $r[8].error -ne 'invalid_snapshot' -or
        $r[9].tokens -ne 258 -or $r[9].context -ne 256 -or $r[9].windows -ne 2 -or
        $r[9].bytes -ne 257 -or $r[9].bits -le 0 -or !$r[10].PSObject.Properties['text'] -or
        $r[11].targets -ne 768 -or $r[11].cuda.teacher -le 0) { throw 'Context or partial evaluation failure' }
    if ((Get-FileHash $save.path).Hash -ne (Get-FileHash $copy.path).Hash) { throw 'Rebuild changed training state' }
    if ($r[15].step -ne 2 -or $r[15].targets -ne 768 -or $r[15].rows.Count -ne 3 -or
        $r[18].steps -ne 4 -or ![double]::IsFinite($r[18].loss) -or $r[19] -ne 512 -or
        $r[20].step -ne 5 -or $r[20].targets -ne 2048 -or $r[20].rows.Count -ne 4) { throw 'Variable training geometry failed' }
    $replay = Invoke-Worker @($open,@{op='restore';path=$save.path},@{op='context';rows=3;context=256},$queries[15])
    $tolerance = if ($Gpu) { 0.0001 } else { 0 }
    if ($replay[1].step -ne 1 -or [math]::Abs($replay[3].loss-$r[15].loss) -gt $tolerance) { throw 'Rebuilt replay mismatch' }
    Write-Output "$device 384=$($r[4].loss) 768=$($r[15].loss) replay=$($replay[3].loss) tail_bits=$($r[9].bits) kl=$($r[18].loss)"

    # fit uses teacher A at update 2 and the selected teacher at update 4.
    # Rebuilding the context forces a fresh teacher graph for the control.
    $other = $open.Clone()
    $other.seed = 103
    $teacherB = @{op='teacher';path="$dir/other.bt";docs=$docs}
    $saved = Invoke-Worker @($other,@{op='save';versioned=$true;path=$teacherB.path})
    if ($saved[1].step -ne 0) { throw 'Missing second teacher' }
    $prefix = @($open,$queries[17],@{op='fit';steps=2;rate=0.002})
    $fit = @{op='fit';steps=4;rate=0.002}
    $unchanged = Invoke-Worker ($prefix+@($fit))
    $switched = Invoke-Worker ($prefix+@($teacherB,$fit))
    $rebuilt = Invoke-Worker ($prefix+@($teacherB,@{op='context';context=256;rows=3},@{op='context';context=128;rows=3},$fit))
    foreach ($result in $unchanged[-1],$switched[-1],$rebuilt[-1]) {
        if ($result.steps -ne 4 -or ($result.loss -isnot [double] -and $result.loss -isnot [long]) -or
            ![double]::IsFinite($result.loss)) { throw 'Missing teacher loss' }
    }
    $a = $unchanged[-1].loss
    $b = $switched[-1].loss
    $fresh = $rebuilt[-1].loss
    if ($switched[3] -ne $r[17] -or $rebuilt[3] -ne $r[17] -or $rebuilt[4] -ne 256 -or $rebuilt[5] -ne 128 -or
        [math]::Abs($fresh-$a) -le $tolerance -or [math]::Abs($fresh-$b) -gt $tolerance) {
        throw "Teacher replacement failed A=$a B=$b rebuilt=$fresh"
    }
    Write-Output "$device teacher replacement A=$a B=$b rebuilt=$fresh"
} finally { $env:Path=$old }
