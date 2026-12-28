# Exercise package capabilities outside the workspace against an exact pushed revision.
param([Parameter(Mandatory)][string]$Revision)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if ($Revision -notmatch '^[a-f0-9]{40}$') { throw 'Supply a full commit SHA' }
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) "bloodtorch-consumer-$([guid]::NewGuid())")
Push-Location $dir.FullName
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:Path"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    Copy-Item "$root/examples/one-step/main.blood" .
    'Package { name: "demo", entry: "demo.main" }' | Set-Content package.blood -Encoding ascii
    blood pkg add github:tribaxat/blood-torch --rev $Revision --name bloodtorch --caps Scheduler
    if (!(Select-String -Path package.lock -SimpleMatch -Pattern ('commit: "' + $Revision + '"'))) {
        throw 'Unexpected resolved commit'
    }
    blood check
    blood build demo.main --release -o demo.exe
    ./demo.exe
    Copy-Item "$root/examples/tensor/main.blood" . -Force
    (Get-Content package.blood -Raw).Replace('"demo.main"','"tensor_demo.main"') | Set-Content package.blood -Encoding ascii
    blood check
    blood build tensor_demo.main --release -o tensor.exe
    ./tensor.exe
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
    if ($dir.Parent.FullName -eq (Get-Item -LiteralPath ([IO.Path]::GetTempPath())).FullName.TrimEnd('\') -and
        $dir.Name -match '^bloodtorch-consumer-[a-f0-9-]{36}$') {
        Remove-Item -LiteralPath $dir.FullName -Recurse -Force
    }
}
