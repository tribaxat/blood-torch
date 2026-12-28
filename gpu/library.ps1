# Build a native Blood consumer against the CUDA library with no trainer CLI.
param(
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" }),
    [switch]$Run
)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$tools="$root\.tools"
$stage="$root\runs\cuda-sdk"
$cudaRoot=(Resolve-Path -LiteralPath $Cuda).Path
. "$root\scripts\windows.ps1"
New-Item -ItemType Directory -Force -Path "$stage\lib","$stage\demo" | Out-Null
'Workspace { members: ["lib","demo"] }' | Set-Content "$stage\workspace.blood" -Encoding ascii
'Package { name: "cuda_example", entry: "cuda_example.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, allow_ffi: true }] }' | Set-Content "$stage\demo\package.blood" -Encoding ascii
Copy-Item -LiteralPath "$root\examples\one-step\cuda.blood.txt" -Destination "$stage\demo\main.blood" -Force
Get-ChildItem "$root\*.blood" -File | Where-Object { $_.Name -notin 'workspace.blood','package.blood','checks.blood','training_tests.blood','tensor_tests.blood' } | Copy-Item -Destination "$stage\lib" -Force
Get-ChildItem "$PSScriptRoot\*.blood" -File | Where-Object { $_.Name -notin 'main.blood','package.blood' } | Copy-Item -Destination "$stage\lib" -Force
Get-Content "$PSScriptRoot\package.blood" | Where-Object {$_ -notmatch 'entry:'} | Set-Content "$stage\lib\package.blood" -Encoding ascii
$old=$env:Path,$env:LIB,$env:BLOOD_CC
Push-Location $stage
try {
    $env:Path="$tools\bin;$tools\llvm\bin;$cudaRoot\bin\x86_64;$cudaRoot\bin;$env:Path"
    $env:BLOOD_CC="$tools\llvm\bin\clang-23.exe"
    $env:LIB="$stage;$cudaRoot\lib\x64;$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    @('LIBRARY cublas64_13.dll','EXPORTS','cublasCreate_v2','cublasDestroy_v2','cublasSetStream_v2','cublasSgemm_v2','cublasSgemmStridedBatched') | Set-Content cublas.def -Encoding ascii
    & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:cublas.def /out:cublas.lib
    if ($LASTEXITCODE) { throw 'cuBLAS import library failed' }
    & "$tools\bin\blood.exe" check
    if ($LASTEXITCODE) { throw 'Check failed' }
    & "$tools\bin\blood.exe" build cuda_example.main --release -o demo.exe
    if ($LASTEXITCODE) {throw 'GPU consumer build failed'}
    if ($Run) {
        & .\demo.exe
        if ($LASTEXITCODE) {throw 'GPU consumer failed'}
    }
} finally {
    Pop-Location
    $env:Path,$env:LIB,$env:BLOOD_CC=$old
}
