# Forward command arguments verbatim. Only the child sees this CUDA DLL path.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root\.tools\cu13" }
$old = $env:Path
try {
    $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
    & "$root\bloodtorch-gpu.exe" @args
    if ($LASTEXITCODE) { throw "BloodTorch GPU failed ($LASTEXITCODE)" }
} finally {
    $env:Path = $old
}
