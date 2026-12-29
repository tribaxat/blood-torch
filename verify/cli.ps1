#Requires -Version 7.4
# Exercise the actual CLI parser, file writes and both reload commands.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$dir = (New-Item -ItemType Directory "$PSScriptRoot/../runs/cli-$([guid]::NewGuid())").FullName
$cli = "$PSScriptRoot/../bloodtorch.exe"
function Assert-Refused([string[]]$Arguments, [string]$Reason) {
    $output = & $cli @Arguments 2>&1 | Out-String
    if ($LASTEXITCODE -ne 1 -or $output -notlike "*$Reason*") { throw "Expected refusal for $Arguments, got $output" }
}
foreach ($mode in 'train','train-v3') {
    $size = if ($mode -eq 'train') { 'small' } else { '1x32' }
    $path = "$dir/$mode.bt"
    $output = & $cli $mode $size 1 $path 42 1
    if ($LASTEXITCODE -or !($output -match '^updates=1 tokens=2048 .*reload=verified$')) { throw "$mode failed" }
    $hash = (Get-FileHash $path).Hash
    Assert-Refused @($mode,$size,1,$path) 'File already exists'
    if ($hash -ne (Get-FileHash $path).Hash) { throw "$mode modified the original" }
    $score = & $cli score $path
    if ($LASTEXITCODE -or $score -notmatch '^validation=([0-9.]+)$' -or [double]$Matches[1] -le 0) { throw "Bad score $score" }
    $evaluation = & $cli eval $path
    if ($LASTEXITCODE -or $evaluation[0] -cne "reloaded $score" -or $evaluation[1] -notlike 'sample: *') {
        throw "Evaluation disagrees with score for $mode"
    }
    Write-Output "$mode $score, reload and overwrite refusal passed"
}
foreach ($values in @(@(0,42,1),@(1,0,1),@(1,42,9))) {
    Assert-Refused @('train','small',$values[0],"$dir/bad.bt",$values[1],$values[2]) 'std.Malformed'
}
if (Test-Path "$dir/bad.bt") { throw 'Invalid training created a file' }
[IO.File]::WriteAllText("$dir/bad.bt",'BT01')
foreach ($mode in 'score','eval') { Assert-Refused @($mode,"$dir/bad.bt") 'std.Malformed' }
Write-Output 'Invalid steps, seed, worker count and truncated checkpoint refused'
