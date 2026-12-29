param(
    [string]$Tools = "$PSScriptRoot\.tools",
    [string]$OutputFile = "bloodtorch.exe",
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$Tools = (Resolve-Path -LiteralPath $Tools).Path
$blood = Join-Path $Tools 'bin\blood.exe'
$cc = Join-Path $Tools 'llvm\bin\clang-23.exe'
. "$PSScriptRoot\scripts\windows.ps1"
$old = $env:Path, $env:BLOOD_CC, $env:LIB
Push-Location $PSScriptRoot
try {
    $env:Path = "$Tools\bin;$Tools\llvm\bin;$env:Path"
    $env:BLOOD_CC = $cc
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    # Blood stops root source discovery at a nested package, even for untracked files.
    $runs = Join-Path $PSScriptRoot 'runs'
    New-Item -ItemType Directory -Force -Path $runs | Out-Null
    if (!(Test-Path -LiteralPath "$runs/package.blood")) {
        New-Item -ItemType File -Path "$runs/package.blood" -Value 'Package { name: "scratch" }' | Out-Null
    }
    & $blood check
    if ($LASTEXITCODE) { throw 'Blood check failed' }
    if (!$CheckOnly) {
        & $blood test
        if ($LASTEXITCODE) { throw 'Blood tests failed' }
        & $blood build btcli.main --release -o $OutputFile
        if ($LASTEXITCODE) { throw 'Build failed' }
        & $blood build demo.main --release -o runs/one-step.exe
        if ($LASTEXITCODE) { throw 'Library example build failed' }
        & "$PSScriptRoot\runs\one-step.exe"
        if ($LASTEXITCODE) { throw 'Library example failed' }
        & $blood build tensor_demo.main --release -o runs/tensor.exe
        if ($LASTEXITCODE) { throw 'Tensor example build failed' }
        & "$PSScriptRoot\runs\tensor.exe"
        if ($LASTEXITCODE) { throw 'Tensor example failed' }
    }
} finally {
    Pop-Location
    $env:Path, $env:BLOOD_CC, $env:LIB = $old
}
