#Requires -Version 7.4
# Exercise isolated and combined readouts on a frozen, seeded CPU model.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. "$PSScriptRoot/worker-fixture.ps1"
$dir = (New-Item -ItemType Directory "$PSScriptRoot/../runs/adapters-$([guid]::NewGuid())").FullName
$open = @{size='1x32';docs=@();seed=42;workers=1}
$docs = @('A red kite. '*16)
$lesson = @{ids=@(256,65,32,114,101,100);start=1;length=4}
$cases = @{
    rank4 = @{op='adapt';steps=2;docs=$docs}
    recall = @{op='adapt';steps=2;docs=$docs;recall=$true;lessons=@($lesson)*16}
    translation = @{op='adapt';steps=2;docs=@('red Spanish: rojo');translation=$true}
}
$clear = @{op='clear_adapter'}
foreach ($name in $cases.Keys) {
    $adapt = $cases[$name]
    $score = @{op='score';docs=$adapt.docs}
    $save = @{op='save_adapter';path="$dir/$name.bta"}
    $load = @{op='load_adapter';path=$save.path}
    $before = @{op='save';path="$dir/$name-before.bt";versioned=$true}
    $after = @{op='save';path="$dir/$name-after.bt";versioned=$true}
    $r = Invoke-WorkerFixture @($open,$before,$score,$adapt,$score,$save,$after,$clear,$score,$load,$score)
    if ($r[3].steps -ne 2 -or $r[3].loss -le 0 -or ![double]::IsFinite($r[3].loss)) { throw "$name training failed" }
    foreach ($i in 2,4,8,10) {
        if ($r[$i].bits -le 0 -or ![double]::IsFinite($r[$i].bits)) { throw "$name invalid score $i" }
    }
    if ($r[2].bits -eq $r[4].bits -or $r[2].bits -ne $r[8].bits -or $r[4].bits -ne $r[10].bits) {
        throw "$name scores do not reflect training, clearing and restoring"
    }
    if ((Get-FileHash $before.path).Hash -ne (Get-FileHash $after.path).Hash) { throw "$name changed the base" }
    $fresh = Invoke-WorkerFixture @($open,$load,$score)
    if ($fresh[2].bits -ne $r[4].bits) { throw "$name failed in a fresh process" }
    $hash = (Get-FileHash $save.path).Hash
    $null = Invoke-WorkerFixture @($open,$load,$save) 'std.sys.IoError'
    if ((Get-FileHash $save.path).Hash -ne $hash) { throw "$name overwrote a saved adapter" }
    Write-Output "$name base=$($r[2].bits) restored=$($fresh[2].bits)"
}
$bad = "$dir/invalid.bta"
[IO.File]::WriteAllText($bad,'{"width":32,"vocab":257,"recall":false,"factors":[]}')
foreach ($request in @(
    @{op='load_adapter';path=$bad}
    @{op='save_adapter';path="$dir/missing.bta"}
    @{op='adapt';steps=0;docs=$docs}
    @{op='adapt';recall=$true;docs=$docs;lessons=@($lesson)*15}
    @{op='adapt';translation=$true;docs=@('missing delimiter')}
)) { $null = Invoke-WorkerFixture @($open,$request) 'std.Malformed' }
Write-Output 'Adapter refusals passed'

# The readouts can coexist. Neither should change raw model logits or base exports.
$loadRank = @{op='load_adapter';path="$dir/rank4.bta"}
$loadTranslation = @{op='load_adapter';path="$dir/translation.bta"}
$saveBoth = @{op='save_adapter';path="$dir/both.bta"}
$base = @{op='save';path="$dir/both.bt";versioned=$true}
$logits = @{op='logits';ids=@(256,65)}
$score = @{op='score';docs=@('red Spanish: rojo')}
$both = Invoke-WorkerFixture @(
    $open,$logits,$score,$loadRank,$score,$loadTranslation,$score,$logits,$saveBoth,$base,
    $clear,$score,$loadTranslation,$score,$loadRank,$score
)
foreach ($i in 2,4,6,11,13,15) {
    if ($both[$i].bits -le 0 -or ![double]::IsFinite($both[$i].bits)) { throw "Invalid score at $i" }
}
if ($both[6].bits -eq $both[4].bits -or $both[6].bits -eq $both[13].bits -or
    $both[6].bits -ne $both[15].bits -or $both[2].bits -ne $both[11].bits) {
    throw 'Both readouts must contribute regardless of load order, and both must clear'
}
if ($both[1].logits.Count -ne 257 -or ($both[1].logits -join ',') -ne ($both[7].logits -join ',') -or
    (Get-FileHash $base.path).Hash -ne (Get-FileHash "$dir/rank4-before.bt").Hash -or
    (Get-FileHash $saveBoth.path).Hash -ne (Get-FileHash $loadTranslation.path).Hash) {
    throw 'Raw logits, base export or BTA1 save precedence changed'
}
Write-Output 'Combined readouts, unmodified logits and independent exports passed'
