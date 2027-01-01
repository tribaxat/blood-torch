param(
    [switch]$Gpu,
    [string]$OutputDirectory,
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" })
)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
if (!$OutputDirectory) { $OutputDirectory="$root\runs" }
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$out=(Resolve-Path -LiteralPath $OutputDirectory).Path
$tools="$root\.tools"
$variant=if ($Gpu) {'cuda'} else {'cpu'}
$stage="$root\runs\worker-$variant"
New-Item -ItemType Directory -Force -Path $stage | Out-Null
. "$root\scripts\windows.ps1"
. "$root\scripts\modules.ps1"
$old=$env:Path,$env:LIB,$env:BLOOD_CC
Push-Location $stage
try {
    $env:Path="$tools\bin;$tools\llvm\bin;$env:Path"
    $env:BLOOD_CC="$tools\llvm\bin\clang-23.exe"
    $env:LIB="$stage;$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    # Establish the package boundary before the root compiler can see staged sources.
    if ($Gpu) {
        Copy-Item -LiteralPath "$root\gpu\package.blood" -Destination . -Force
    } else {
        'Package { name: "bloodtorch", entry: "bloodtorch.main" }' | Set-Content package.blood -Encoding ascii
    }
    $workerModules = $trainingModules + @('adapter','btp2','checkpoint','cpu_decode','concordance','inspect','tokenizer','training','translation')
    $workerModules += if ($Gpu) { $cudaTensorModules } else { $deviceModules }
    foreach ($name in $workerModules) {
        Copy-Item -LiteralPath "$root\$name.blood" -Destination . -Force
    }
    Copy-Item -LiteralPath "$PSScriptRoot\$variant\backend.blood" -Destination . -Force
    Copy-Item -LiteralPath "$PSScriptRoot\worker.blood" -Destination . -Force
    Copy-Item -LiteralPath "$PSScriptRoot\accumulate.blood" -Destination . -Force
    Copy-Item -LiteralPath "$PSScriptRoot\lessons.blood" -Destination . -Force
    Copy-Item -LiteralPath "$PSScriptRoot\btp2_file.blood" -Destination . -Force
    Copy-Item -LiteralPath "$PSScriptRoot\snapshot_file.blood" -Destination . -Force
    Copy-Item -LiteralPath "$PSScriptRoot\adjust.blood" -Destination . -Force
    if ($Gpu) {
        $env:LIB="$Cuda\lib\x64;$env:LIB"
        Get-ChildItem "$root\gpu\*.blood" -Exclude main.blood,package.blood | Copy-Item -Destination . -Force
        @('LIBRARY cublas64_13.dll','EXPORTS','cublasCreate_v2','cublasDestroy_v2','cublasSetStream_v2','cublasSgemm_v2','cublasSgemmStridedBatched') | Set-Content cublas.def -Encoding ascii
        & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:cublas.def /out:cublas.lib
        if ($LASTEXITCODE) { throw 'Could not create cuBLAS import library' }
    }
    & "$tools\bin\blood.exe" check
    if ($LASTEXITCODE) { throw 'Worker check failed' }
    & "$tools\bin\blood.exe" build bloodtorch.main --release -o "$out\bloodtorch-$variant.exe"
    if ($LASTEXITCODE) { throw 'Worker build failed' }
} finally {
    Pop-Location
    $env:Path,$env:LIB,$env:BLOOD_CC=$old
}
