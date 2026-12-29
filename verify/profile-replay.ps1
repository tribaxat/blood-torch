#Requires -Version 7.4
# A rejected CPU profiling request must leave the next sampled update intact.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. "$PSScriptRoot/worker-fixture.ps1"
$dir = (New-Item -ItemType Directory "$PSScriptRoot/../runs/profile-replay-$([guid]::NewGuid())").FullName
$open = @{size='1x32';docs=@('One two three. '*24);rows=1;workers=1;seed=42}
$before = @{op='save';path="$dir/before.btr";resume=$true;versioned=$true}
$after = $before.Clone()
$after.path = "$dir/after.btr"
$step = @{op='step'}
$expected = $before.Clone()
$expected.path = "$dir/control.btr"
$actual = $before.Clone()
$actual.path = "$dir/retry.btr"
$control = Invoke-WorkerFixture @($open,$step,$expected)
# Explicit offsets bypass the automatic sampler and isolate the refusal.
$explicit = Invoke-WorkerFixture @($open,@{op='step';profile=$true;offsets=@(0)},$step) -ErrorsAt @{1='requires_cuda'}
if ($explicit[2].step -ne 1 -or $explicit[2].loss -ne $control[1].loss) {
    throw 'Even the explicit-offset refusal changed the next sampled step'
}
$retry = Invoke-WorkerFixture @($open,$before,@{op='step';profile=$true},$after,$step,$actual) -ErrorsAt @{2='requires_cuda'}
foreach ($sample in $control[1],$explicit[2],$retry[4]) {
    if (($sample.loss -isnot [double] -and $sample.loss -isnot [long]) -or
        ![double]::IsFinite($sample.loss) -or $sample.loss -le 0) {
        throw 'Expected a finite positive numeric loss after sampling'
    }
}
if ($retry[1].step -ne 0 -or $retry[3].step -ne 0 -or $retry[4].step -ne 1 -or $control[1].step -ne 1) {
    throw 'Wrong step counter around CPU profiling refusal'
}
if ((Get-FileHash $before.path).Hash -ne (Get-FileHash $after.path).Hash -or $retry[4].loss -ne $control[1].loss -or
    (Get-FileHash $expected.path).Hash -ne (Get-FileHash $actual.path).Hash) {
    throw "CPU profiling refusal changed replay. Control loss $($control[1].loss), retry loss $($retry[4].loss). See $dir"
}
Write-Output 'CPU profiling refusal preserves the complete snapshot and next loss'
