# PowerShell 7, fresh child processes, no system changes. Build both trainers first.
param(
    [Parameter(Mandatory)][string]$Torch,
    [string]$Nvidia = "$Torch\..\nvidia",
    [ValidateSet('small','medium','large','all')][string]$Size='all',
    [switch]$ReuseReference
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$Torch = (Resolve-Path -LiteralPath $Torch).Path
$Nvidia = (Resolve-Path -LiteralPath $Nvidia).Path
$Cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root\.tools\cu13" }
$old = $env:Path,$env:INCLUDE,$env:LIB,$env:CUDA_VISIBLE_DEVICES,$env:CUDA_DEVICE_ORDER
Push-Location $root
try {
    $dir = "runs\gpu-$(Get-Date -Format yyyyMMdd-HHmmss)"
    New-Item -ItemType Directory -Path $dir | Out-Null
    $env:CUDA_VISIBLE_DEVICES='0'
    $env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
    $native = "$Cuda\bin\x86_64;$Cuda\bin;$env:WINDIR\System32;$env:WINDIR"
    $ref = "$Torch\lib;$Nvidia\cu13\bin\x86_64;$Nvidia\cudnn\bin;$Nvidia\cusparselt\bin;$env:WINDIR\System32;$env:WINDIR"
    if (!$ReuseReference) {
        . "$root\scripts\windows.ps1"
        $h = "${env:ProgramFiles(x86)}\Windows Kits\10\Include\$($sdk.Name)"
        $env:INCLUDE="$msvc\include;$h\ucrt;$h\shared;$h\um;$h\winrt;$Torch\include;$Torch\include\torch\csrc\api\include"
        $env:LIB="$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
        $env:Path="$msvc\bin\Hostx64\x64;$env:Path"
        $crt = "$root\.tools\cuda-crt"
        if (!(Test-Path -LiteralPath "$crt\include\crt\host_defines.h")) {
            $zip = "$root\.tools\cuda-crt.zip"
            curl.exe --fail --silent --show-error --location --retry 2 'https://developer.download.nvidia.com/compute/cuda/redist/cuda_crt/windows-x86_64/cuda_crt-windows-x86_64-13.2.86-archive.zip' --output $zip
            if ($LASTEXITCODE -or (Get-FileHash -LiteralPath $zip).Hash -ne 'a8d61bacb23bbc7131b9ccff0876abec3edb68f3b767bfb0377e5571892e9c19') {throw 'Bad CUDA headers archive'}
            New-Item -ItemType Directory -Force -Path $crt | Out-Null
            tar.exe -xf $zip -C $crt --strip-components 1
            if ($LASTEXITCODE) {throw 'Cannot unpack headers'}
        }
        $env:INCLUDE="$crt\include;$Nvidia\cu13\include;$env:INCLUDE"
        cl.exe /nologo /MD /EHsc /std:c++20 /bigobj /O2 /W0 verify\torch_gpu.cpp /Foruns\torch_gpu.obj /link /LIBPATH:"$torch\lib" torch_cpu.lib torch_cuda.lib c10.lib c10_cuda.lib "/INCLUDE:?warp_size@cuda@at@@YAHXZ" /OUT:runs\torch_gpu.exe
        if($LASTEXITCODE){throw 'build failed'}
    }
    Write-Output "Reports in $dir"
    nvidia-smi --query-gpu=name,driver_version,memory.total,temperature.gpu,utilization.gpu --format=csv | Tee-Object "$dir\gpu.csv"
    Get-FileHash bloodtorch.exe,bloodtorch-gpu.exe,runs\torch_gpu.exe | Export-Csv "$dir\executables.csv"
    $sizes = if ($Size -eq 'all') { 'small','medium','large' } else { $Size }
    $modes = 'blood','graph','eager'
    $results = @()
    foreach ($s in $sizes) {
        $env:Path = $native
        .\bloodtorch-gpu.exe check $s | Tee-Object "$dir\$s-check.log"
        if ($LASTEXITCODE) { throw "Gradient check failed for $s" }
        $fixture = "$dir\$s-1.bin"
        for ($r=0; $r -lt 3; $r++) {
            for ($j=0; $j -lt 3; $j++) {
                $mode = $modes[($j+$r)%3]
                $base = "$dir\$s-$($r+1)-$mode"
                if ($mode -eq 'blood') {
                    $env:Path=$native
                    $batch = "$dir\$s-$($r+1).bin"
                    .\bloodtorch-gpu.exe bench $s "$base.bt" $batch | Tee-Object "$base.log"
                    if ($LASTEXITCODE) { throw "BloodTorch failed for $base" }
                    if ((Get-FileHash $batch).Hash -ne (Get-FileHash $fixture).Hash) { throw 'Batches changed' }
                } else {
                    $env:Path=$ref
                    .\runs\torch_gpu.exe $fixture $mode "$base.bt" | Tee-Object "$base.log"
                    if ($LASTEXITCODE) { throw "LibTorch failed for $base" }
                }
                $env:Path=$native
                $score = .\bloodtorch.exe score "$base.bt"
                if ($LASTEXITCODE -or $score -notmatch '^validation=([0-9.]+)$') { throw "Evaluation failed for $base" }
                $validation=[double]$Matches[1]
                $score | Add-Content "$base.log"
                $log = Get-Content "$base.log"
                $times = @($log | ForEach-Object { if ($_ -match 'ms_per_step=([0-9.]+)') { [double]$Matches[1] } } | Sort-Object)
                $first = ($log | Where-Object { $_ -match '^step=1 loss=' }) -replace '^step=1 loss=',''
                if ($mode -eq 'blood' -and $r -eq 0) { $expected=[double]$first }
                if (!$first -or [Math]::Abs([double]$first-$expected) -gt 0.0001 -or $times.Count -ne 5 -or $times[0] -le 0 -or $validation -ge $expected) { throw "Invalid comparison for $base" }
                $results += [pscustomobject]@{ Size=$s; Round=$r+1; Order=$j+1; Mode=$mode; MedianMs=$times[2]; TokensPerSec=[Math]::Round(2048000/$times[2]); Validation=$validation; FirstLoss=$first; InputHash=(Get-FileHash $fixture).Hash }
                $results | Export-Csv "$dir\results.csv"
            }
        }
    }
    $summary = foreach ($s in $sizes) {
        foreach ($mode in $modes) {
            $rows = @($results | Where-Object { $_.Size -eq $s -and $_.Mode -eq $mode } | Sort-Object MedianMs)
            [pscustomobject]@{ Size=$s; Mode=$mode; Ms=$rows[1].MedianMs; MinMs=$rows[0].MedianMs; MaxMs=$rows[2].MedianMs; TokensPerSec=$rows[1].TokensPerSec; MedianValidation=($rows.Validation | Sort-Object)[1] }
        }
    }
    $summary | Export-Csv "$dir\summary.csv"
    $summary | Format-Table
} finally {
    Pop-Location
    $env:Path,$env:INCLUDE,$env:LIB,$env:CUDA_VISIBLE_DEVICES,$env:CUDA_DEVICE_ORDER = $old
}
