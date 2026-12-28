#Requires -Version 7.4
# Train a non-GPT classifier from a package outside the library, using public
# functions only, and reload it in a second process. The protocol is fixed in
# docs/classifier.md. The script reports every seed, then checks that process two
# reproduces the logits of process one in every bit, and that a damaged file and
# a file of another width are refused with the parameters unchanged.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = New-Item -ItemType Directory -Path "$root/runs/classifier-$([guid]::NewGuid().ToString('n'))"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
Copy-Item "$root/examples/classifier/main.blood" "$dir/app"
(Get-Content "$root/examples/classifier/package.blood" -Raw).Replace('"../.."','"../lib"') | Set-Content "$dir/app/package.blood" -Encoding ascii
Push-Location $dir
try {
    # The Python launcher is installed in WINDIR itself, so leave that out.
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    if (Get-Command python,python3,py -ErrorAction SilentlyContinue) { throw 'Python is on the restricted path' }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    blood build classifier_demo.main --release -o classifier.exe
    if ($LASTEXITCODE) { throw 'Build failed' }
    Write-Output "built in $([int]$clock.Elapsed.TotalSeconds) s"

    $table = (./classifier.exe table 2>&1 | Out-String).Trim()
    $code = $LASTEXITCODE
    Write-Output $table
    $rows = [regex]::Matches($table,'(?m)^seed (\d+) (linear|mlp) ')
    if ($rows.Count -ne 10) { throw "Expected 10 trained rows, got $($rows.Count)" }
    if ($code) { throw "Protocol not met (exit $code), see the seeds above" }
    Write-Output "all five seeds meet the protocol (trained in $([int]$clock.Elapsed.TotalSeconds) s)"

    $one = (./classifier.exe save 101 32 model.bin logits.bin 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE) { throw "Process one failed: $one" }
    $m = [regex]::Match($one,'^saved seed 101 test_correct \d+/600 logits 7200 bytes digest (\d+)$')
    if (!$m.Success) { throw "Unexpected output from process one: $one" }
    $two = (./classifier.exe load model.bin logits.bin 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE) { throw "Process two failed: $two" }
    if ($two -ne "loaded 7200 bytes equal digest $($m.Groups[1].Value)") { throw "Reloaded logits differ: $one versus $two" }
    Write-Output "reloaded predictions match bit for bit: $two"

    # A damaged file, and a file saved from a model of another width.
    $good = [IO.File]::ReadAllBytes("$dir/model.bin")
    $flipped = $good.Clone(); $flipped[0] = $flipped[0] -bxor 1
    [IO.File]::WriteAllBytes("$dir/flipped.bin",$flipped)
    [IO.File]::WriteAllBytes("$dir/short.bin",$good[0..($good.Length-4)])
    $ver = $good.Clone(); $ver[4] = $ver[4] -bxor 1
    [IO.File]::WriteAllBytes("$dir/version.bin",$ver)
    [IO.File]::WriteAllBytes("$dir/long.bin",[byte[]]($good + [byte]0))
    $nan = $good.Clone(); $nan[$nan.Length-1] = 0x7f; $nan[$nan.Length-2] = 0xc0
    [IO.File]::WriteAllBytes("$dir/nan.bin",$nan)
    $three = (./classifier.exe save 101 16 narrow.bin narrow-logits.bin 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE) { throw "Narrow save failed: $three" }
    foreach ($case in @(@('flipped.bin','Malformed'),@('short.bin','Malformed'),@('nan.bin','Malformed'),@('version.bin','Malformed'),@('long.bin','Malformed'),@('narrow.bin','Mismatch'))) {
        $out = (./classifier.exe load $case[0] logits.bin 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -eq 0) { throw "Process accepted $($case[0]): $out" }
        if ($out -notmatch "refused ParamBytesError\.$($case[1]).*parameters unchanged true") { throw "Not refused cleanly for $($case[0]): $out" }
        if ($out -match "^loaded") { throw "Process used a refused file $($case[0]): $out" }
        Write-Output "refused as expected: $($case[0]) ($($case[1]), parameters unchanged)"
    }
    # A command line that is not well formed is a typed refusal, never a trap.
    foreach ($bad in @(@(),@('load'),@('save'),@('save','0','32','a.bin','b.bin'),@('save','2147483647','32','a.bin','b.bin'),@('save','101','4096','a.bin','b.bin'))) {
        $out = (./classifier.exe @bad 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -eq 0 -or $out -notmatch 'blood failure: classifier_demo.Outcome' -or $out -match 'trap') { throw "Bad arguments not refused cleanly ($($bad -join ' ')): $out" }
    }
    Write-Output "refused as expected: six malformed command lines"
    Write-Output "total $([int]$clock.Elapsed.TotalSeconds) s"
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
}
# A refused file exits nonzero, which the CI shell would report.
exit 0
