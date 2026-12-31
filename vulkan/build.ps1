# Builds the Vulkan check program from copies in runs/vulkan-build. The import library for the
# driver's vulkan-1.dll is made from the names the bindings use, so no Vulkan SDK is needed.
param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tools = "$root\.tools"
$stage = "$root\runs\vulkan-build"
. "$root\scripts\windows.ps1"
$old = $env:Path,$env:LIB,$env:BLOOD_CC
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Push-Location $stage
try {
    $env:Path = "$tools\bin;$tools\llvm\bin;$env:Path"
    $env:BLOOD_CC = "$tools\llvm\bin\clang-23.exe"
    $env:LIB = "$stage;$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    Get-ChildItem -Filter *.blood | Remove-Item
    Copy-Item -Path "$PSScriptRoot\*.blood" -Destination . -Force
    & "$tools\bin\blood.exe" check
    if ($LASTEXITCODE) { throw 'Vulkan check failed' }
    if (!$CheckOnly) {
        $names = (Select-String -Path "$PSScriptRoot\vulkan.blood" -Pattern '= "(vk\w+)"' -AllMatches).Matches | ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique
        @('LIBRARY vulkan-1.dll','EXPORTS') + $names | Set-Content vulkan-1.def -Encoding ascii
        & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:vulkan-1.def /out:vulkan-1.lib
        if ($LASTEXITCODE) { throw 'Vulkan import library failed' }
        & "$tools\bin\blood.exe" build --release -o "$root\bloodtorch-vulkan.exe"
        if ($LASTEXITCODE) { throw 'Vulkan build failed' }
    }
} finally {
    Pop-Location
    $env:Path,$env:LIB,$env:BLOOD_CC = $old
}
