# Builds the Vulkan check program from copies in runs/vulkan-build, with the CPU model, AdamW and the story corpus of
# the root as the reference of the training update. The import library for the
# driver's vulkan-1.dll is made from the names the bindings use, so no Vulkan SDK is needed.
# On macOS (arm64) the same names give a C file that opens the Vulkan loader at run time.
param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tools = "$root\.tools"
$stage = "$root\runs\vulkan-build"
. "$root\scripts\modules.ps1"
$reference = ($modelModules + 'adamw','stories') | ForEach-Object { Join-Path $root "$_.blood" }
if ($IsMacOS) {
    # Blood cannot link a library weakly. Each Vulkan function becomes a jump through a pointer that
    # bloodtorch_vulkan_load sets, so the program starts on a Mac without libvulkan.1.dylib.
    New-Item -ItemType Directory -Force -Path $stage | Out-Null
    Push-Location $stage
    try {
        Get-ChildItem -Filter *.blood | Remove-Item
        Copy-Item -Path "$PSScriptRoot/*.blood" -Destination . -Force
        Copy-Item -Path $reference -Destination . -Force
        $names = (Select-String -Path "$PSScriptRoot/vulkan.blood" -Pattern '= "(vk\w+)"' -AllMatches).Matches | ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique
        @(
            '#include <dlfcn.h>'
            '#define JUMP(f) __attribute__((used, visibility("hidden"))) void *bt_##f; __asm__(".text\n.p2align 2\n.globl _" #f "\n_" #f ":\nadrp x16, _bt_" #f "@PAGE\nldr x16, [x16, _bt_" #f "@PAGEOFF]\nbr x16\n");'
            '#define FIND(f) if (!(bt_##f = dlsym(h, #f))) return 0;'
            $names | ForEach-Object { "JUMP($_)" }
            'int bloodtorch_vulkan_load(void) {'
            '    void *h = dlopen("libvulkan.1.dylib", RTLD_NOW);'
            '    if (!h) return 0;'
            $names | ForEach-Object { "    FIND($_)" }
            '    return 1;'
            '}'
        ) | Set-Content vulkan-loader.c -Encoding ascii
        & "$tools/blood/blood" check
        if ($LASTEXITCODE) { throw 'Vulkan check failed' }
        if (!$CheckOnly) {
            & "$tools/blood/blood" build --release -o "$root/bloodtorch-vulkan"
            if ($LASTEXITCODE) { throw 'Vulkan build failed' }
        }
    } finally {
        Pop-Location
    }
    return
}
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
    Copy-Item -Path $reference -Destination . -Force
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
