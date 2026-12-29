#Requires -Version 7.4
# Timing of the CUDA tensors and their backward pass against the CPU operators and
# the CPU tape on the same fixtures (verify/cuda-tensors-benchmark.blood.txt). Not
# run in CI. It needs an NVIDIA GPU, runs alone on an idle machine, and writes raw
# windows, kernel launch counts, memory points and the hardware record to a new
# folder in runs/. It makes no claim itself and prints no ratios.
#
# What is measured: wall time from std.perf.now_ns inside the program, between two
# device synchronizations, of `reps` calls per window. Operator cases use resident
# tensors. Transfer cases include the copy. The forward case includes copying the
# parameters and the batch to the device. The backward case includes reading the
# gradients back. Memory is the context's byte count and the driver's free memory.
param(
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" })
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (!$smi) { throw 'No NVIDIA driver found (nvidia-smi is missing). This benchmark needs a CUDA GPU.' }
$gpu = @(& nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,compute_cap,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1)
if ($LASTEXITCODE -or !$gpu.Count -or "$gpu" -match 'failed|error|No devices') { throw "No usable NVIDIA GPU: $gpu" }
$found = Resolve-Path -LiteralPath $Cuda -ErrorAction SilentlyContinue
if (!$found -or !(Test-Path -LiteralPath "$($found.Path)/bin/x86_64/cublas64_13.dll")) { throw "CUDA 13 toolkit not found at '$Cuda' (cublas64_13.dll missing). Set BLOODTORCH_CUDA or pass -Cuda." }
$cudaRoot = $found.Path
$names = 'bloodtorch-cpu','bloodtorch-cuda','bloodtorch-gpu','bloodtorch','check','torch_gpu'
if (Get-Process -Name $names -ErrorAction SilentlyContinue) { throw 'Competing bloodtorch process' }
$load = @(1..4 | ForEach-Object { Start-Sleep -Milliseconds 250; [int](& nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) })
if (($load | Measure-Object -Maximum).Maximum -ge 40) { throw "The GPU is busy (utilization $($load -join ',')%). Run this benchmark alone." }
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:LIB,$env:BLOOD_CC
$dir = (New-Item -ItemType Directory -Path "$root/runs/cuda-tensors-bench-$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -notin 'workspace.blood','package.blood','checks.blood' -and $_.Name -notlike '*_tests.blood' } | Copy-Item -Destination "$dir/lib"
Get-ChildItem "$root/gpu/*.blood" -File | Where-Object { $_.Name -notin 'main.blood','package.blood' } | Copy-Item -Destination "$dir/lib"
Get-Content "$root/gpu/package.blood" | Where-Object { $_ -notmatch 'entry:' } | Set-Content "$dir/lib/package.blood" -Encoding ascii
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
'Package { name: "cuda_tensors_bench", entry: "cuda_tensors_bench.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [.Scheduler], allow_ffi: true }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
Copy-Item "$PSScriptRoot/cuda-tensors-benchmark.blood.txt" "$dir/app/main.blood"
$meta = [ordered]@{
    revision = git -C $root rev-parse HEAD
    dirty = [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
    gpu = ($gpu -join ';')
    gpu_columns = 'name, driver_version, memory.total, memory.used, compute_cap, clocks.sm, clocks.max.sm, power.draw, temperature.gpu'
    gpu_load_before = $load
    # A count only: names and paths of other programs are private to the machine.
    other_compute_processes_before = @(& nvidia-smi --query-compute-apps=pid --format=csv,noheader).Count
    cuda_toolkit = (Split-Path $cudaRoot -Leaf)
    blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
    clang = ((& "$root/.tools/llvm/bin/clang-23.exe" --version) | Select-Object -First 1)
    os = [Environment]::OSVersion.VersionString
    cpu = (Get-CimInstance Win32_Processor).Name.Trim()
    logical_cores = [Environment]::ProcessorCount
    memory_bytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    build = 'blood build --release, default CPU target. The PTX is assembled by the driver, target sm_86. The CPU variants run the library as the CPU worker does, on one thread.'
    cpu_load_percent_before = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
    guards = 'before timing the program asserts that z is bit-identical to the CPU, that the loss agrees within 1e-5 relative and that both gradients agree within 1e-4 of the largest CPU gradient'
    program_sha256 = (Get-FileHash "$PSScriptRoot/cuda-tensors-benchmark.blood.txt").Hash
    library_sha256 = (Get-FileHash "$root/gpu/tensor_cuda.blood").Hash
    tape_sha256 = (Get-FileHash "$root/gpu/tensor_cuda_tape.blood").Hash
    dtype = 'fp32'
    warmup_windows = 2
    sample_windows = 5
    timing_boundary = 'Cuda.sync(0) with its status checked, then now_ns, reps of one case, Cuda.sync(0), now_ns. Device calls also wait for their own kernel.'
}
Push-Location $dir
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$cudaRoot/bin/x86_64;$cudaRoot/bin;$env:Path"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$dir;$cudaRoot\lib\x64;$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    @('LIBRARY cublas64_13.dll','EXPORTS','cublasCreate_v2','cublasDestroy_v2','cublasSetStream_v2','cublasSgemm_v2','cublasSgemmStridedBatched') | Set-Content cublas.def -Encoding ascii
    & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:cublas.def /out:cublas.lib | Out-Null
    blood check | Out-Null
    blood build cuda_tensors_bench.main --release -o bench.exe | Out-Null
    if (Get-Process -Name $names -ErrorAction SilentlyContinue) { throw 'Competing bloodtorch process' }
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $lines = @(./bench.exe)
    if ($LASTEXITCODE) { throw "Benchmark exited with $LASTEXITCODE" }
    $meta.run_seconds = [math]::Round($watch.Elapsed.TotalSeconds,1)
    $meta.gpu_after = ((& nvidia-smi --query-gpu=memory.used,clocks.sm,power.draw,temperature.gpu --format=csv,noheader) -join ';')
    $meta.cpu_load_percent_after = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
} finally {
    Pop-Location
    $env:Path,$env:LIB,$env:BLOOD_CC = $old
}
$lines | Set-Content "$dir/raw.txt"
$fixtures = @(Get-ChildItem "$dir/*.f32" -File | Sort-Object Name)
if (($fixtures.Name -join ',') -ne 'large-b.f32,large-w.f32,large-x.f32,small-b.f32,small-w.f32,small-x.f32') { throw 'Missing CUDA fixture' }
$fixtures | ForEach-Object {
    [pscustomobject]@{file=$_.Name; bytes=$_.Length; sha256=(Get-FileHash $_.FullName).Hash}
} | Export-Csv "$dir/fixtures.csv" -NoTypeInformation
$windows = @(); $dispatch = @(); $memory = @()
foreach ($line in $lines) {
    $f = $line -split ','
    if ($f[0] -eq 'window' -and $f.Count -eq 8) {
        $windows += [pscustomobject]@{ geometry=$f[1]; case=$f[2]; variant=$f[3]; phase=$f[4]; window=[int]$f[5]; reps=[long]$f[6]; ns=[long]$f[7]
            ns_per_call=[math]::Round([long]$f[7]/[long]$f[6]) }
    } elseif ($f[0] -eq 'dispatch' -and $f.Count -eq 7) {
        $dispatch += [pscustomobject]@{ geometry=$f[1]; case=$f[2]; add=[int]$f[3]; mul=[int]$f[4]; sum=[int]$f[5]; matmul=[int]$f[6] }
    } elseif ($f[0] -eq 'memory' -and $f.Count -eq 5) {
        $memory += [pscustomobject]@{ geometry=$f[1]; point=$f[2]; live_bytes=[long]$f[3]; free_bytes=[long]$f[4] }
    } elseif ($line -notmatch '^(device|sink) ') { throw "Unexpected output line: $line" }
}
# Every case has 7 windows per variant and one dispatch line, per geometry.
foreach ($g in 'small','large') {
    foreach ($c in 'upload','download','add_bcast','mul','sum_axis0','matmul','forward','backward','sum_all') {
        foreach ($v in 'cpu','cuda') {
            $n = @($windows | Where-Object { $_.geometry -eq $g -and $_.case -eq $c -and $_.variant -eq $v }).Count
            if ($n -ne 7) { throw "Missing windows for $g $c $v ($n)" }
        }
        if (@($dispatch | Where-Object { $_.geometry -eq $g -and $_.case -eq $c }).Count -ne 1) { throw "Missing dispatch for $g $c" }
    }
    if (@($dispatch | Where-Object { $_.geometry -eq $g -and $_.case -eq 'sum_all' -and $_.sum -eq 1 }).Count -ne 1) { throw "Missing scalar sum launch for $g" }
    $last = @($memory | Where-Object { $_.geometry -eq $g })[-1]
    if ($last.point -ne 'after_release' -or $last.live_bytes -ne 0) { throw "Device bytes were not returned for $g" }
}
if (!($lines -match '^sink .* live_bytes_at_close 0$')) { throw 'The program did not close with zero live bytes' }
$windows | Export-Csv "$dir/windows.csv" -NoTypeInformation
$dispatch | Export-Csv "$dir/dispatch.csv" -NoTypeInformation
$memory | Export-Csv "$dir/memory.csv" -NoTypeInformation
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
[ordered]@{ meta=$meta; windows=$windows; dispatch=$dispatch; memory=$memory } | ConvertTo-Json -Depth 5 | Set-Content "$dir/results.json"
Write-Host "gpu=$($meta.gpu) windows=$($windows.Count) run_seconds=$($meta.run_seconds)"
Write-Host "Raw windows are in windows.csv. Estimates (medians, ratios) are not computed here."
