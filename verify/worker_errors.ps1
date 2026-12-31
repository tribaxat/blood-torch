#Requires -Version 7.4
# Invalid requests get an error object, keep the worker alive and leave its state and files untouched.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. "$PSScriptRoot/worker-fixture.ps1"
$dir = (New-Item -ItemType Directory "$PSScriptRoot/../runs/worker-errors-$([guid]::NewGuid())").FullName
$open = @{size='1x32';docs=@('abc '*48);workers=1;rows=1;seed=42}
$step = @{op='step';rate=0.002}
function Save($name) { @{op='save';resume=$true;versioned=$true;path="$dir/$name.btr"} }

# A second shape for the mismatched teacher, saved once from its own session.
$other = @{size='2x32';docs=$open.docs;workers=1;rows=1}
$shape = @{op='save';versioned=$true;path="$dir/two-layers.bt"}
$null = Invoke-WorkerFixture @($other,$shape)

$refusals = @(
    @{request=@{op='frobnicate'};error='unknown_op'}
    @{request=@{op=7};error='unknown_op'}
    @{request=@{prompt='a'};error='unknown_op'}
    @{request=@{op='generate';length=2049};error='invalid_generate'}
    @{request=@{op='generate';length='x'};error='invalid_generate'}
    @{request=@{op='generate';temperature=-1.0};error='invalid_generate'}
    @{request=@{op='generate';seed=0};error='invalid_generate'}
    @{request=@{op='generate';seed=2147483647};error='invalid_generate'}
    @{request=@{op='score';docs=@()};error='invalid_docs'}
    @{request=@{op='score';docs=@('')};error='invalid_docs'}
    @{request=@{op='score';docs='abc'};error='invalid_docs'}
    @{request=@{op='score';docs=@(1,2)};error='invalid_docs'}
    @{request=@{op='score'};error='invalid_docs'}
    @{request=@{op='step';rate=0};error='invalid_rate'}
    @{request=@{op='step';rate=0.5};error='invalid_rate'}
    @{request=@{op='step';rate='fast'};error='invalid_rate'}
    @{request=@{op='fit';steps=10;rate=0};error='invalid_rate'}
    @{request=@{op='fit';steps=10;rate=1};error='invalid_rate'}
    @{request=@{op='teacher';path=$shape.path;docs=$open.docs};error='teacher_shape'}
)
$existing = Save 'exists'
$refusals += @{request=$existing;error='path_exists'}

# The refused session sees every refusal between the same valid steps as the control.
$control = Invoke-WorkerFixture @($open,$step,(Save 'a-control'),$step,(Save 'b-control'),@{op='generate';prompt='a';length=8;seed=5})
$requests = @($open,$step,$existing,(Save 'a-refused'))
$errors = @{}
foreach ($case in $refusals) {
    $errors[$requests.Count] = $case.error
    $requests += $case.request
}
$requests += @((Save 'c-refused'),$step,(Save 'b-refused'),@{op='generate';prompt='a';length=8;seed=5})
$r = Invoke-WorkerFixture $requests $null $errors
$existingHash = (Get-FileHash "$dir/exists.btr").Hash
foreach ($pair in @(@('a-control','a-refused'),@('a-control','c-refused'),@('b-control','b-refused'))) {
    if ((Get-FileHash "$dir/$($pair[0]).btr").Hash -ne (Get-FileHash "$dir/$($pair[1]).btr").Hash) {
        throw "Refusals changed the state: $($pair -join ' vs ')"
    }
}
if ($existingHash -ne (Get-FileHash "$dir/a-control.btr").Hash) { throw 'A refused save changed the existing snapshot' }
if ($r[-3].step -ne $control[3].step -or $r[-3].loss -ne $control[3].loss -or $r[-1].text -cne $control[5].text) {
    throw 'The next valid request differs from the uninterrupted control'
}
if (@(Get-ChildItem $dir -Filter '*.tmp').Count) { throw 'A refused save left a temporary file' }
Write-Output "Refused $($refusals.Count) requests; the worker, its snapshots and the next step matched the control"

# A save over the caller's budget names the budget and creates nothing.
$small = $open.Clone()
$small.snapshot_budget_bytes = 1000
$big = Save 'over-budget'
$r = Invoke-WorkerFixture @($small,$big,@{op='generate';prompt='a';length=4;seed=5}) -ErrorsAt @{1='snapshot_budget'}
if ((Test-Path $big.path) -or @(Get-ChildItem $dir -Filter 'over-budget*').Count -or $null -eq $r[2].text) {
    throw 'The over-budget save left a file or ended the worker'
}
Write-Output 'A save over the snapshot budget is refused without a file'

# Failures that must still end the worker, and the open-time refusal reply.
$null = Invoke-WorkerFixture @($open,@{op='logits';ids=@()}) 'std.Malformed'
$bad = $open.Clone()
$bad.size = 'huge'
$stderr = "$dir/open.stderr"
$out = @((ConvertTo-Json -InputObject $bad -Compress) | & "$PSScriptRoot/../runs/bloodtorch-cpu.exe" 2> $stderr)
if ($LASTEXITCODE -ne 1 -or $out.Count -ne 1 -or (ConvertFrom-Json $out[0]).error -cne 'open_failed' -or
    (Get-Content $stderr -Raw) -notlike '*blood failure: std.Malformed*') { throw "Open refusal: exit $LASTEXITCODE, $out" }
Write-Output 'An open-time refusal writes an error object and exits with its failure'
