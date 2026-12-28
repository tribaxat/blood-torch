#Requires -Version 7.4
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false # test deliberate failures below
$root = Split-Path -Parent $PSScriptRoot
$cli = "$root/bloodtorch.exe"
$device = if ($Gpu) { 'cuda' } else { 'cpu' }
$worker = "$root/runs/bloodtorch-$device.exe"
$path = "$root/runs/config-$([guid]::NewGuid()).bt"
$old = $env:Path
try {
    if ($Gpu) {
        $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
        $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
    }
    $config = & $cli config 1x32 256 | ConvertFrom-Json
    if ($LASTEXITCODE -or $config.params -ne 20992 -or $config.heads -ne 1 -or $config.context -ne 256) {
        throw 'Unexpected CLI geometry'
    }
    $start = @{size='1x32';context=256;docs=@('A small blue bird. '*64);seed=42} | ConvertTo-Json -Compress
    $result = @($start,'{"op":"step"}','quit' | & $worker | ConvertFrom-Json)
    if ($LASTEXITCODE -or $result.Count -ne 2 -or $result[0].params -ne 20992 -or
        ($result[0].config | ConvertTo-Json -Compress) -ne ($config | ConvertTo-Json -Compress) -or
        $result[1].step -ne 1 -or ![double]::IsFinite($result[1].loss) -or $result[1].loss -le 0) {
        throw 'Worker geometry or update mismatch'
    }
    Write-Output "$($result[0].device) parameters=$($config.params) loss=$($result[1].loss)"
    foreach ($size in '0x64','1x33','18446744073709551615x32','1x18446744073709551616') {
        $null = & $cli config $size 2>&1
        if (!$LASTEXITCODE) { throw "Accepted invalid size $size" }
    }
    $save = @{op='save';path=$path;resume=$true} | ConvertTo-Json -Compress
    $errorText = $start,$save,'quit' | & $worker 2>&1 | Out-String
    if (!$LASTEXITCODE -or $errorText -notlike '*Legacy checkpoints*' -or (Test-Path -LiteralPath $path)) {
        throw 'Custom worker save should fail before creating a legacy file'
    }
    $null = & $cli train 1x32 1 $path 42 2>&1
    if (!$LASTEXITCODE -or (Test-Path -LiteralPath $path)) { throw 'Custom CLI created a legacy file' }
    # Actions propagates the last native exit code. End with a positive control.
    $preset = & $cli config small | ConvertFrom-Json
    if ($LASTEXITCODE -or $preset.params -ne 116544) { throw 'Preset configuration failed' }
} finally {
    $env:Path = $old
}
