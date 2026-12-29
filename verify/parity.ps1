# Run separately with pwsh -File verify/parity.ps1
param(
    [string]$Tools = "$PSScriptRoot\..\.tools",
    [Parameter(Mandatory)][string]$Torch,
    [string]$Support = "$Torch\..\nvidia\cu13\bin\x86_64"
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$Tools = (Resolve-Path -LiteralPath $Tools).Path
$Torch = (Resolve-Path -LiteralPath $Torch).Path
. "$root\scripts\windows.ps1"
. "$root\scripts\modules.ps1"
$h = "${env:ProgramFiles(x86)}\Windows Kits\10\Include\$($sdk.Name)"
$dir = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ("bloodtorch-" + [guid]::NewGuid().ToString('N')))
$old = $env:Path,$env:LIB,$env:INCLUDE,$env:BLOOD_CC,$env:CUDA_VISIBLE_DEVICES
Push-Location $dir.FullName
try {
    foreach ($source in @('package') + $modelModules) {
        Copy-Item -LiteralPath "$root\$source.blood" -Destination .
    }
    Copy-Item -LiteralPath "$PSScriptRoot\fixture.blood.txt" -Destination main.blood
    $env:LIB="$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    $env:BLOOD_CC="$Tools\llvm\bin\clang-23.exe"
    $env:Path="$Tools\bin;$Tools\llvm\bin;$env:Path"
    & "$Tools\bin\blood.exe" build bloodtorch.main --release -o fixture.exe
    if ($LASTEXITCODE) { throw 'Fixture compilation failed' }
    .\fixture.exe
    if ($LASTEXITCODE) { throw 'Fixture failed' }

    $env:CUDA_VISIBLE_DEVICES='-1'
    $env:INCLUDE="$msvc\include;$h\ucrt;$h\shared;$h\um;$h\winrt;$Torch\include;$Torch\include\torch\csrc\api\include"
    $env:Path="$msvc\bin\Hostx64\x64;$Torch\lib;$Support;$env:Path"
    cl.exe /nologo /MD /EHsc /std:c++20 /bigobj /O2 /W0 "$PSScriptRoot\reference.cpp" /link /LIBPATH:"$Torch\lib" torch_cpu.lib c10.lib /OUT:reference.exe
    if ($LASTEXITCODE) { throw 'Reference compilation failed' }
    .\reference.exe
    if ($LASTEXITCODE) { throw 'LibTorch comparison failed' }
} finally {
    Pop-Location
    $env:Path,$env:LIB,$env:INCLUDE,$env:BLOOD_CC,$env:CUDA_VISIBLE_DEVICES = $old
    if ($dir.Parent.FullName -eq (Get-Item -LiteralPath $env:TEMP).FullName -and $dir.Name -match '^bloodtorch-[a-f0-9]{32}$') {
        Remove-Item -LiteralPath $dir.FullName -Recurse -Force
    }
}
