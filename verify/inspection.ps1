#Requires -Version 7.4
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. "$PSScriptRoot/worker-fixture.ps1"
$dir = (New-Item -ItemType Directory "$PSScriptRoot/../runs/inspection-$([guid]::NewGuid())").FullName
$open = @{size='1x32';docs=@('AB');seed=42;workers=1}
$question = @{prompt='A';options=@('B','C','B','D')}
$read = @{op='read';questions=@($question)}
$mute = @{op='ablated';questions=@($question);layer=0;head=0}
$scan = @{op='xray';prompt='AB'}
$item = @{prompt='A';answer='B'}
$quiz = @{op='quiz';items=@($item)}
$batch = @($item)*8
$projection = @{op='projection';batches=@(,$batch)*8;seed=42;path="$dir/folded.bt";versioned=$true}
$logits = @{op='logits';ids=@(256,65,66)}
$r = Invoke-WorkerFixture @($open,$read,$mute,$scan,$quiz,$logits,$projection,$logits,$read)
foreach ($i in 1,2,8) {
    $row = $r[$i].losses[0]
    if ($r[$i].losses.Count -ne 1 -or $row.Count -ne 4 -or $row[0] -ne $row[2]) { throw "Option order $i" }
    foreach ($v in $row) { if ($v -le 0 -or ![double]::IsFinite($v)) { throw "Invalid loss $i" } }
}
if ($r[1].losses[0][0] -eq $r[2].losses[0][0] -or ($r[1].losses[0] -join ',') -ne ($r[8].losses[0] -join ',')) {
    throw 'Ablation must affect the copy only'
}
$x = $r[3]
if (($x.tokens -join ',') -cne '(end),A,B' -or $x.looks.Count -ne 3 -or $x.top.Count -ne 5 -or
    $x.p -le 0 -or $x.p -ne $x.top[0].p -or $x.knockouts.Count -ne 1 -or $x.forming.Count -ne 1 -or
    [math]::Abs(($x.looks | Measure-Object -Sum).Sum-1) -gt 1e-6) { throw 'Inconsistent attention or top predictions' }
# Byte tokenizer scores exactly " B." for this row.
if ($r[4].count -ne 3 -or $r[4].correct.Count -ne 1 -or $r[4].correct[0] -isnot [bool] -or
    $r[4].nats -le 0 -or ![double]::IsFinite($r[4].nats)) { throw 'Invalid quiz result' }
$folded = Invoke-WorkerFixture @(@{base=$projection.path;docs=@()},$logits)
if ($r[6].updates -ne 8 -or $r[5].logits.Count -ne 257 -or $folded[1].logits.Count -ne 257 -or
    ($r[5].logits -join ',') -ne ($r[7].logits -join ',') -or
    ($r[5].logits -join ',') -eq ($folded[1].logits -join ',')) { throw 'Projection must update only the exported model' }
foreach ($bad in @(
    @{op='read';questions=@(@{prompt='A';options=@('B','C','D')})}
    @{op='ablated';layer=0;head=1;questions=@($question)}
    @{op='quiz';items=@($item)*9}
    @{op='projection';batches=@(,$batch)*7;seed=42;path="$dir/bad.bt";versioned=$true}
)) { $null = Invoke-WorkerFixture @($open,$bad) 'std.Malformed' }
if (Test-Path "$dir/bad.bt") { throw 'Invalid projection created a file' }
Write-Output 'Read, ablation, xray, quiz and isolated projection passed'

# Inspect after two updates so the moving average differs from live weights.
$job = @{size='1x32';rows=1;workers=1;seed=42;docs=@('ABCD '*48)}
$step = @{op='step';ema=0.25}
$export = @{op='save';versioned=$true;path="$dir/average.bt"}
$save = @{op='save';versioned=$true;resume=$true;path="$dir/inspected.btr"}
$baseline = $save.Clone()
$baseline.path = "$dir/control.btr"
$control = Invoke-WorkerFixture @($job,$step,$step,$step,$baseline)
$project = $projection.Clone()
$project.path = "$dir/projected.bt"
$plain = $project.Clone()
$plain.path = "$dir/projected-control.bt"
$live = Invoke-WorkerFixture @($job,$step,$step,$export,$scan,$mute,$quiz,$read,$project,$step,$save)
$reloaded = Invoke-WorkerFixture @(@{base=$export.path;docs=@()},$scan,$mute,$read)
if (($live[4] | ConvertTo-Json -Depth 8 -Compress) -cne ($reloaded[1] | ConvertTo-Json -Depth 8 -Compress)) {
    throw 'Xray must inspect the same moving average as the exported model'
}
if ($live[5].losses[0].Count -ne 4 -or $live[7].losses[0].Count -ne 4 -or
    ($live[5].losses[0] -join ',') -eq ($live[7].losses[0] -join ',') -or
    ($live[5].losses[0] -join ',') -ne ($reloaded[2].losses[0] -join ',') -or
    ($live[7].losses[0] -join ',') -ne ($reloaded[3].losses[0] -join ',')) {
    throw 'Ablation must mute the head in the same weights used by read'
}
# The projection trains on live weights. Averaging must not replace the folded result.
$reference = Invoke-WorkerFixture @($job,@{op='step'},@{op='step'},$plain)
if ($live[8].updates -ne 8 -or $reference[3].updates -ne 8 -or
    (Get-FileHash $project.path).Hash -eq (Get-FileHash $export.path).Hash -or
    (Get-FileHash $project.path).Hash -ne (Get-FileHash $plain.path).Hash) {
    throw 'Projection export discarded the folded weights while averaging'
}
if ($live[9].step -ne 3 -or $control[3].step -ne 3 -or
    $live[9].loss -le 0 -or ![double]::IsFinite($live[9].loss) -or $live[9].loss -ne $control[3].loss -or
    (Get-FileHash $save.path).Hash -ne (Get-FileHash $baseline.path).Hash) {
    throw 'Inspection changed the next update'
}
Write-Output 'Averaged xray and ablation, live projection export and exact replay passed'

# One A -> B observation, matching concordance_tests.blood. Fixed CRC covers
# little-endian words except the checksum slot. No index writer is required.
$words = [uint32[]]::new(8264)
([uint32[]](1,257,1,1000,1000,928333223,0,1)).CopyTo($words,0)
for ($i=4619; $i -lt 8263; $i++) { $words[$i]=1 }
$words[8263] = 146870401
$data = [byte[]]::new(4*$words.Length)
[Buffer]::BlockCopy($words,0,$data,0,$data.Length)
$index = @{op='index';path="$dir/fixture.idx"}
[IO.File]::WriteAllBytes($index.path,$data)
$score = @{op='score';docs=@('AB')}
$r = Invoke-WorkerFixture @($open,$score,$index,$score,$scan)
if ($r[2] -ne 8264 -or $r[3].bits -ge $r[1].bits -or $r[4].forming[-1].part -ne 'Manuals index') {
    throw 'Expected the suffix index to favor B after A'
}
$data[20] = $data[20] -bxor 1
[IO.File]::WriteAllBytes($index.path,$data)
$null = Invoke-WorkerFixture @($open,$index) 'std.Malformed'
Write-Output 'Index scoring and corrupt checksum rejection passed'
