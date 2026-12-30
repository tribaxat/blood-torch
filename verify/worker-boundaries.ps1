#Requires -Version 7.4
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. "$PSScriptRoot/worker-fixture.ps1"
$dir = (New-Item -ItemType Directory "$PSScriptRoot/../runs/worker-boundaries-$([guid]::NewGuid())").FullName
$open = @{size='1x32';docs=@('A','B');seed=42}
$sample = @{op='generate';prompt='A';length=8;seed=11}
$r = Invoke-WorkerFixture @(
    $open
    @{op='stream'}
    @{op='encode';docs=$open.docs}
    @{op='prefill'}
    @{op='decode'}
    @{op='begin'}
    $sample
    @{op='reset'}
    $sample
    @{op='generate';length=0}
) -ErrorsAt @{3='unsupported_cache';4='unsupported_cache';5='accumulation_disabled'}
if (($r[1] -join ',') -ne '256,65,256,66' -or ($r[2].ids -join ',') -ne ($r[1] -join ',') -or
    ($r[0].starts -join ',') -ne '0,2,4') { throw 'Wrong document boundaries' }
if (!$r[7].reset -or !$r[6].text -or $r[6].text -cne $r[8].text -or $r[9].text -cne '') {
    throw 'Seeded generation or reset failed'
}
foreach ($bad in @(
    @{op='unknown'}
    @{op='logits';ids=@(257)}
    @{op='logits';ids=@()}
    @{op='generate';length=2049}
    @{op='generate';seed=0}
    @{op='score';docs=@()}
    @{op='fit';steps=0;rate=0.002}
)) { $null = Invoke-WorkerFixture @($open,$bad) 'std.Malformed' }
Write-Output 'Stream, encoding, generation, reset, CPU refusals and malformed requests passed'

# These architectures both have 75,968 parameters at vocabulary 387.
# Only the first is a valid teacher for a plain five-layer student.
$corpus = (0..299 | ForEach-Object { ' word{0:d3}' -f $_ }) -join ''
$student = @{size='5x32';docs=@($corpus,$corpus);merges=130;rows=1;workers=1}
$other = $student.Clone()
$other.size = '1x64'
$other.memory = $true
$export = @{op='save';versioned=$true;path="$dir/student.bt"}
$teacher = @{op='teacher';path=$export.path;docs=$student.docs}
$same = Invoke-WorkerFixture @($student,$export,$teacher)
$export.path = "$dir/other.bt"
$teacher.path = $export.path
$different = Invoke-WorkerFixture @($other,$export,$teacher)
if ($same[0].vocab -ne 387 -or $same[0].params -ne 75968 -or $different[0].params -ne $same[0].params -or
    $same[2] -le 129 -or $different[2] -ne $same[2]) { throw 'Teacher collision fixture failed' }
$null = Invoke-WorkerFixture @($student,$teacher) 'std.Malformed'
Write-Output 'An equal parameter count cannot substitute for a matching teacher architecture'

# The final representable update must still produce a reloadable BTR3.
$initial = @{size='1x32';docs=@('abc '*48);workers=1;rows=1;accumulate=$true}
$near = @{op='save';resume=$true;versioned=$true;path="$dir/near-limit.btr"}
$intro = Invoke-WorkerFixture @($initial,$near)
$file = [IO.File]::ReadAllBytes($near.path)
if ([BitConverter]::ToUInt32($file,12) -ne 4 -or [BitConverter]::ToUInt32($file,16) -ne 0) {
    throw 'Expected an explicit row count and no merges'
}
$maxStep = 1000000000000L
[BitConverter]::GetBytes($maxStep-1).CopyTo($file,52+4*$intro[0].params)
[IO.File]::WriteAllBytes($near.path,$file)
$resume = $initial.Clone()
$resume.resume = $true
$resume.base = $near.path
$limit = $near.Clone()
$limit.path = "$dir/at-limit.btr"
$r = Invoke-WorkerFixture @($resume,@{op='step'},$limit)
if ($r[0].step -ne $maxStep-1 -or $r[1].step -ne $maxStep -or $r[2].step -ne $maxStep) {
    throw 'Last permitted step did not commit'
}
$resume.base = $limit.path
$null = Invoke-WorkerFixture @($resume,@{op='step'}) 'std.Malformed'
$again = $near.Clone()
$again.path = "$dir/unchanged.btr"
$r = Invoke-WorkerFixture @($resume,@{op='begin';targets=128},$again) -ErrorsAt @{1='invalid_update'}
if ($r[0].step -ne $maxStep -or $r[2].step -ne $maxStep -or
    (Get-FileHash $again.path).Hash -ne (Get-FileHash $limit.path).Hash) { throw 'Refused begin changed the checkpoint' }
Write-Output 'The last permitted update reloads and further steps and accumulation are refused'

# A rejected packet between chunks must preserve the pending gradient.
$job = @{size='1x32';docs=@();rows=1;workers=1;accumulate=$true}
$begin = @{op='begin';targets=129}
$full = @{op='micro';windows=@(0..128)}
$last = @{op='micro';windows=@(1..129);mask=@(1)+@(0)*127}
$save = @{op='save';resume=$true;versioned=$true;path="$dir/control.btr"}
$control = Invoke-WorkerFixture @($job,$begin,$full,$last,$save)
$retry = $save.Clone()
$retry.path = "$dir/retry.btr"
$r = Invoke-WorkerFixture @(
    $job, $full, $begin, $full, $begin
    @{op='micro';windows=@(0)}
    @{op='micro';windows=@(0..128);mask=@(1)}
    @{op='micro';windows=@(0..128);mask=@(2)+@(0)*127}
    @{op='micro';windows=@(0..127)+@(257)}
    @{op='micro';windows=@(0..128);mask=@(0)*128}
    $full, $last, $retry
) -ErrorsAt @{
    1='no_pending_update';4='update_pending';5='invalid_windows';6='invalid_mask';7='invalid_mask'
    8='invalid_token';9='invalid_target_count';10='invalid_target_count'
}
if ($r[3].remaining -ne 1 -or !$r[11].committed -or $r[11].chunks -ne 2 -or $r[11].step -ne 1 -or
    $r[11].loss -ne $control[3].loss -or (Get-FileHash $save.path).Hash -ne (Get-FileHash $retry.path).Hash) {
    throw 'Invalid packet changed the pending update'
}
Write-Output 'Rejected microbatches preserve the next update and full snapshot'

# Frozen BTP1 with width 8, one layer, no merges. The sole nonzero token
# embedding is A. Position 1 alone contributes to its logit on input B.
$width = 8
$norm = 257*$width + 12*$width*$width + 13*$width
$positions = $norm + 2*$width
$weights = [single[]]::new($positions + 128*$width)
$weights[65*$width] = 1
$weights[$norm] = 1
$weights[$positions+$width] = 1
$header = [uint32[]](0x31505442,1,$width,$width,[BitConverter]::SingleToUInt32Bits(1e-5),0)
$bytes = [byte[]]::new(24+4*$weights.Length)
[Buffer]::BlockCopy($header,0,$bytes,0,24)
[Buffer]::BlockCopy($weights,0,$bytes,24,4*$weights.Length)
$frozen = @{base="$dir/frozen.btp";docs=@()}
[IO.File]::WriteAllBytes($frozen.base,$bytes)
$r = Invoke-WorkerFixture @($frozen,@{op='plan'},@{op='logits';ids=@(66)},@{op='logits';ids=@(66,66)}) -ErrorsAt @{1='frozen_model'}
$expected = (1-1/8)/[math]::Sqrt(7/64+1e-5)
if ($r[0].config.position -ne 'absolute' -or $r[2].logits.Count -ne 257 -or $r[2].logits[65] -ne 0 -or
    $r[3].logits.Count -ne 257 -or [math]::Abs($r[3].logits[65]-$expected) -gt 1e-6) { throw 'Absolute position readout failed' }
$null = Invoke-WorkerFixture @($frozen,@{op='step';windows=@(65)*2064}) 'std.Malformed'
$bytes[12] = 4
[IO.File]::WriteAllBytes($frozen.base,$bytes)
$null = Invoke-WorkerFixture @($frozen) 'std.Malformed'
Write-Output 'BTP1 absolute positions, frozen training and invalid head width passed'

# The same shape with zero weights and one merge that joins "a" to 0xC2, the
# first byte of both U+00AA, a letter, and U+00B2, a number.
$merged = [byte[]]::new($bytes.Length+8+4*$width)
[Buffer]::BlockCopy([uint32[]]($header[0..4]+@(1,97,194)),0,$merged,0,32)
$frozen.base = "$dir/merged.btp"
[IO.File]::WriteAllBytes($frozen.base,$merged)
$r = Invoke-WorkerFixture @($frozen,@{op='encode';docs=@("a$([char]0xAA)","a$([char]0xB2)")})
if ($r[0].vocab -ne 258 -or ($r[1].ids -join ',') -ne '256,257,170,256,97,194,178') {
    throw "Imported tokenizer joined a number to a letter: $($r[1].ids -join ',')"
}
Write-Output 'The imported tokenizer separates non-ASCII numbers from letters'
