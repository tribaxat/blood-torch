param(
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" }),
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tools = "$root\.tools"
$stage = "$root\runs\gpu-build"
$cudaRoot = (Resolve-Path -LiteralPath $Cuda).Path
. "$root\scripts\windows.ps1"
. "$root\scripts\modules.ps1"
$old = $env:Path,$env:LIB,$env:BLOOD_CC
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Push-Location $stage
try {
    $env:Path = "$tools\bin;$tools\llvm\bin;$env:Path"
    $env:BLOOD_CC = "$tools\llvm\bin\clang-23.exe"
    $env:LIB = "$stage;$cudaRoot\lib\x64;$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    # Keep staged modules out of concurrent root package discovery.
    Copy-Item -LiteralPath "$PSScriptRoot\package.blood" -Destination . -Force
    foreach ($src in $trainingModules + $cudaTensorModules) {
        Copy-Item -LiteralPath "$root\$src.blood" -Destination . -Force
    }
    Copy-Item -Path "$PSScriptRoot\*.blood" -Exclude package.blood -Destination . -Force
    & "$tools\bin\blood.exe" check
    if ($LASTEXITCODE) { throw 'GPU check failed' }
    if (!$CheckOnly) {
        @('LIBRARY cublas64_13.dll','EXPORTS','cublasCreate_v2','cublasDestroy_v2','cublasSetStream_v2','cublasSgemm_v2','cublasSgemmStridedBatched') | Set-Content cublas.def -Encoding ascii
        & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:cublas.def /out:cublas.lib
        if ($LASTEXITCODE) { throw 'cuBLAS import library failed' }
        & "$tools\bin\blood.exe" build --release -o "$root\bloodtorch-gpu.exe"
        if ($LASTEXITCODE) { throw 'GPU build failed' }
    }
} finally {
    Pop-Location
    $env:Path,$env:LIB,$env:BLOOD_CC = $old
}
