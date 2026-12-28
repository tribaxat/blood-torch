#Requires -Version 7.4
# Asserts rows of docs/compatibility.md on the CPU: the supported dtype is accepted and each
# listed unsupported case is refused with the documented typed error. The program is a package
# outside the library and uses public functions only. It needs no GPU and no Python, runs in
# a few seconds after the build and writes to a new folder in runs/. Not part of CI.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = New-Item -ItemType Directory -Path "$root/runs/compatibility-$([guid]::NewGuid().ToString('n'))"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
'Package { name: "compatibility", entry: "compatibility.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" } }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
Copy-Item "$PSScriptRoot/compatibility.blood.txt" "$dir/app/main.blood"
Push-Location $dir
try {
    # The Python launcher is installed in WINDIR itself, so leave that out.
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    if (Get-Command python,python3,py -ErrorAction SilentlyContinue) { throw 'Python is on the restricted path' }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    blood build compatibility.main --release -o compatibility.exe
    if ($LASTEXITCODE) { throw 'Build failed' }
    Write-Output "built in $([int]$clock.Elapsed.TotalSeconds) s"
    $out = (./compatibility.exe 2>&1 | Out-String).Trim()
    $code = $LASTEXITCODE
    Write-Output $out
    if ($code) { throw "A row of docs/compatibility.md no longer holds (exit $code)" }
    $summary = [regex]::Match($out,'(?m)^rows (\d+) failed 0$')
    if (!$summary.Success -or [int]$summary.Groups[1].Value -lt 70) { throw 'The program did not report all rows' }
    if ($out -cmatch '(?m)^FAILED') { throw 'A row failed' }
    Write-Output "all $($summary.Groups[1].Value) rows hold (total $([int]$clock.Elapsed.TotalSeconds) s)"
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
}
exit 0
