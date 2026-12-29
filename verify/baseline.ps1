#Requires -Version 7.4
# Run in a dedicated pwsh process. Keep all private build logs under runs/.
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$relative = "runs/baseline-$([guid]::NewGuid().ToString('N'))"
$run = (New-Item -ItemType Directory -Path "$root/$relative").FullName
Write-Host "Reports in $relative"
$old = $env:BLOOD_NO_VERDICT_CACHE,$env:CUDA_VISIBLE_DEVICES,$env:CUDA_DEVICE_ORDER
$env:BLOOD_NO_VERDICT_CACHE = '1'
$manifest = [ordered]@{
    schema=1; status='running'; started_utc=[datetime]::UtcNow.ToString('o')
    command='pwsh -NoProfile -File verify/baseline.ps1' + $(if ($Gpu) { ' -Gpu' })
    cuda_requested=[bool]$Gpu; gpu=$null
    protocol=Get-Content -Raw "$PSScriptRoot/baseline-v1.json" | ConvertFrom-Json
}
function Save-Manifest {
    $manifest | ConvertTo-Json -Depth 12 | Set-Content "$run/manifest.json" -Encoding utf8NoBOM
}
function Assert-TrainerIdle {
    if (Get-Process -Name bloodtorch,bloodtorch-gpu,bloodtorch-cpu,bloodtorch-cuda,torch_gpu -ErrorAction SilentlyContinue) {
        throw 'Another trainer is active. Repeat in a quiet interval.'
    }
}
function Build-Inputs {
    $dir = (New-Item -ItemType Directory "$run/inputs").FullName
    Copy-Item package.blood,stories.blood,random.blood -Destination $dir
    Copy-Item verify/baseline-inputs.blood.txt "$dir/main.blood"
    $saved = $env:LIB,$env:BLOOD_CC,$env:Path
    Push-Location $dir
    try {
        $env:LIB="$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
        $env:BLOOD_CC="$root\.tools\llvm\bin\clang-23.exe"
        $env:Path="$root\.tools\bin;$root\.tools\llvm\bin;$env:Path"
        & "$root/.tools/bin/blood.exe" build bloodtorch.main --release -o inputs.exe
        ./inputs.exe
        foreach ($field in $manifest.protocol.stories.sha256_u32_le.PSObject.Properties) {
            $hash = (Get-FileHash "$($field.Name).bin").Hash
            if ($hash -ne $field.Value) { throw "Input mismatch $($field.Name) $hash" }
        }
    } finally {
        Pop-Location
        $env:LIB,$env:BLOOD_CC,$env:Path = $saved
    }
}
function Get-GpuInfo {
    $fields = 'name,driver_version,memory.total,memory.free,power.limit,compute_cap,utilization.gpu'
    $data = nvidia-smi -i 0 "--query-gpu=$fields" --format=csv,noheader,nounits
    $device = $data -split ',\s*'
    if ($device.Count -ne 7) { throw 'Missing NVIDIA device 0' }
    $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
    $blas = Get-Item "$cuda/bin/x86_64/cublas64_13.dll","$cuda/bin/cublas64_13.dll" -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (!$blas) { throw 'CUDA 13 cuBLAS missing' }
    [ordered]@{
        name=$device[0]; driver=$device[1]; total_mib=[int]$device[2]; free_mib=[int]$device[3]
        power_limit_w=$device[4]; compute_capability=$device[5]; utilization_percent=$device[6]
        cublas_file_version=$blas.VersionInfo.FileVersion; cublas_sha256=(Get-FileHash $blas.FullName).Hash
    }
}
function Invoke-Standalone {
    foreach ($round in 1..3) {
        foreach ($size in 'small','medium','large') {
            Assert-TrainerIdle
            $base = "$relative/$size-$round"
            $lines = & ./gpu/run.ps1 bench $size "$base.bt" "$base.bin" | Tee-Object "$base.log"
            Assert-TrainerIdle
            if ($lines[0] -ne "BloodTorch device=$($manifest.gpu.name) size=$size parameters=$($manifest.protocol.presets.$size.parameters) batch=16 context=128 vocab=257 memory=false fp32 seed=42") {
                throw "Unexpected standalone workload $base"
            }
            $hash = (Get-FileHash "$base.bin").Hash
            if ($hash -ne $manifest.protocol.standalone.fixture_sha256.$size) {
                throw "Standalone fixture mismatch $size $round $hash"
            }
            $score = ./bloodtorch.exe score "$base.bt" | Tee-Object "$base-score.log"
            if ($score -notmatch '^validation=([0-9.]+)$' -or
                $lines[-1] -notlike "training_ms=* updates=525 tokens=1075200 $score checkpoint=*") {
                throw "Reload failed $base"
            }
            $validation = $Matches[1]
            if ($lines[2] -notmatch '^step=1 loss=([0-9.]+)$') { throw "Missing first loss $base" }
            $first = $Matches[1]
            foreach ($line in $lines -match 'ms_per_step=') {
                if ($line -notmatch '^step=(\d+) loss=(\S+) ms_per_step=(\S+)$') { throw "Bad timing $base" }
                [pscustomobject]@{
                    size=$size; round=$round; through_step=$Matches[1]; ms_per_step=$Matches[3]
                    last_batch_loss=$Matches[2]; first_loss=$first; validation=$validation; fixture_sha256=$hash
                }
            }
        }
    }
}
Push-Location $root
try {
    $stage = 'inventory'
    . ./scripts/windows.ps1
    $manifest.revision = git rev-parse HEAD
    $manifest.dirty = [bool](git status --porcelain)
    $manifest.training_sources_dirty = [bool](git status --porcelain -- '*.blood' build.ps1 runtime/build.ps1 gpu/build.ps1 gpu/library.ps1 gpu/run.ps1 scripts/windows.ps1 scripts/modules.ps1 examples/one-step/cuda.blood.txt)
    $manifest.harness_sha256 = [ordered]@{}
    foreach ($file in Get-Item verify/baseline*,verify/check-baseline.ps1,verify/workers.ps1,verify/resume.ps1,verify/worker-fixture.ps1) {
        $manifest.harness_sha256[$file.Name] = (Get-FileHash $file.FullName).Hash
    }
    $manifest.tools = [ordered]@{
        blood=./.tools/bin/blood.exe --version
        clang=(./.tools/llvm/bin/clang-23.exe --version)[0]
        msvc=Split-Path $msvc -Leaf
        sdk=$sdk.Name; powershell=$PSVersionTable.PSVersion.ToString(); build='release'
    }
    $manifest.cpu = Get-CimInstance Win32_Processor | Select-Object @{n='Name';e={$_.Name.Trim()}},NumberOfCores,NumberOfLogicalProcessors
    $manifest.os = Get-CimInstance Win32_OperatingSystem | Select-Object Caption,BuildNumber,TotalVisibleMemorySize
    Save-Manifest

    $stage = 'CPU builds and replay'
    Assert-TrainerIdle
    & ./build.ps1 *> "$run/build.log"
    & ./runtime/build.ps1 *> "$run/worker-cpu.log"
    & ./verify/resume.ps1 -PassThru | ConvertTo-Json | Set-Content "$run/resume.json"
    $stage = 'CPU smoke and input hashes'
    ./bloodtorch.exe train small 5 "$relative/cpu.bt" 42 > "$run/cpu.log"
    ./bloodtorch.exe score "$relative/cpu.bt" >> "$run/cpu.log"
    Build-Inputs *> "$run/inputs.log"
    & ./verify/check-baseline.ps1 -Directory $run -ChecksOnly

    if ($Gpu) {
        $stage = 'CUDA builds and parity'
        $env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
        $env:CUDA_VISIBLE_DEVICES='0'
        $manifest.gpu = Get-GpuInfo
        Save-Manifest
        & ./runtime/build.ps1 -Gpu *> "$run/worker-gpu.log"
        & ./gpu/build.ps1 *> "$run/build-gpu.log"
        & ./gpu/library.ps1 -Run | Tee-Object "$run/library.log" | Select-String '^GPU library loss ' |
            ForEach-Object { $_.Line } | Set-Content "$run/cuda.log"
        foreach ($case in 'small','medium','large','small 768 256','small 1024 512') {
            $shape = $case.Split(' ')
            & ./gpu/run.ps1 check @shape >> "$run/cuda.log"
        }
        & ./verify/check-baseline.ps1 -Directory $run -ChecksOnly
        $stage = 'standalone'
        Invoke-Standalone | Export-Csv "$run/standalone.csv" -NoClobber
    }
    $stage = 'workers'
    Assert-TrainerIdle
    & ./verify/workers.ps1 -Gpu:$Gpu | ForEach-Object {
        Assert-TrainerIdle
        $_
    } | Export-Csv "$run/workers.csv" -NoClobber
    $stage = 'validation'
    $manifest.status = 'complete'
    $manifest.finished_utc = [datetime]::UtcNow.ToString('o')
    Save-Manifest
    & ./verify/check-baseline.ps1 -Directory $run
} catch {
    $manifest.status = 'failed'
    $manifest.failed_stage = $stage
    $_ | Out-String | Set-Content "$run/failure.log"
    Save-Manifest
    throw
} finally {
    Pop-Location
    $env:BLOOD_NO_VERDICT_CACHE,$env:CUDA_VISIBLE_DEVICES,$env:CUDA_DEVICE_ORDER = $old
}
