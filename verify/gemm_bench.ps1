#Requires -Version 7.4
# Times FP32 cublasSgemm against cublasGemmEx (BF16 A and B, FP32 accumulate and output) at the 1B shapes 2048x4096x1024 and
# 2048x2048x2048 (#135, protocol in docs/gemm-bench.md). Not run in CI. It needs an NVIDIA GPU, runs alone on an
# idle machine and writes raw windows, sampled clocks and the driver to a new folder in runs/. It makes no claim itself; -Summary
# prints medians and a ratio as an estimate.
#   gemm_bench.ps1                  measure. -Smoke marks the record as a smoke run, which is never evidence.
#   gemm_bench.ps1 -Validate <dir>  reject a record that lacks the driver, the clocks or the raw rows. Needs no GPU.
#   gemm_bench.ps1 -SelfTest        check the validator on a good record and on records without those parts. Needs no GPU.
param(
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" }),
    [switch]$Smoke,
    [string]$Validate,
    [switch]$SelfTest,
    [string]$Summary
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$shapes = '2048x4096x1024','2048x2048x2048'
$variants = 'fp32','bf16'
$warmup = 3; $samples = 15

# Returns the problems of a record folder, empty when it is complete. Reads files only.
function Get-RecordProblems([string]$dir) {
    $bad = @()
    foreach ($f in 'results.json','windows.csv','clocks.csv','raw.txt') { if (!(Test-Path -LiteralPath "$dir/$f")) { $bad += "missing file $f" } }
    if ($bad) { return $bad }
    $meta = (Get-Content -Raw "$dir/results.json" | ConvertFrom-Json).meta
    if (!$meta.driver_version -or "$($meta.driver_version)" -notmatch '^\d+(\.\d+)+$') { $bad += 'no driver version' }
    if (!$meta.gpu) { $bad += 'no GPU name' }
    $clocks = @(Import-Csv "$dir/clocks.csv" | Where-Object { $n = 0; [int]::TryParse("$($_.clocks_sm_mhz)".Trim(), [ref]$n) -and $n -gt 0 })
    if (!$clocks.Count) { $bad += 'no clock samples' }
    if (!$meta.clocks_max_sm_mhz) { $bad += 'no maximum clock' }
    $rows = @(Import-Csv "$dir/windows.csv")
    foreach ($s in $shapes) {
        foreach ($v in $variants) {
            $r = @($rows | Where-Object { $a = 0L; $c = 0L; $_.shape -eq $s -and $_.variant -eq $v -and [long]::TryParse("$($_.ns)", [ref]$a) -and [long]::TryParse("$($_.calls)", [ref]$c) -and $a -gt 0 -and $c -gt 0 })
            if (@($r | Where-Object phase -eq 'sample').Count -ne $samples -or @($r | Where-Object phase -eq 'warmup').Count -ne $warmup) { $bad += "raw rows missing or short for $s $v" }
        }
    }
    $bad
}

function Write-Estimate([string]$dir) {
    $rows = Import-Csv "$dir/windows.csv" | Where-Object phase -eq 'sample'
    foreach ($s in $shapes) {
        $m = foreach ($v in $variants) {
            $x = @($rows | Where-Object { $_.shape -eq $s -and $_.variant -eq $v } | ForEach-Object { [double]$_.ns/[double]$_.calls } | Sort-Object)
            $x[[int][math]::Floor($x.Count/2)]
        }
        $d = $s -split "x"; $flops = 2.0*[double]$d[0]*[double]$d[1]*[double]$d[2]
        Write-Host ("{0}: fp32 {1:N0} ns ({2:N1} TFLOPS), bf16 {3:N0} ns ({4:N1} TFLOPS), fp32/bf16 = {5:N2} (estimate)" -f $s,$m[0],($flops/$m[0]/1000),$m[1],($flops/$m[1]/1000),($m[0]/$m[1]))
    }
}

if ($SelfTest) {
    $base = (New-Item -ItemType Directory -Path "$root/runs/gemm-bench-selftest-$([guid]::NewGuid().ToString('n'))").FullName
    function New-Record([string]$name) {
        $d = (New-Item -ItemType Directory -Path "$base/$name").FullName
        $w = foreach ($s in $shapes) { foreach ($v in $variants) { foreach ($i in 0..($warmup+$samples-1)) {
            [pscustomobject]@{ shape=$s; variant=$v; phase=($i -lt $warmup ? 'warmup' : 'sample'); window=$i; calls=50; ns=(1000000 + 100*$i) } } } }
        $w | Export-Csv "$d/windows.csv" -NoTypeInformation
        @('timestamp,clocks_sm_mhz,clocks_max_sm_mhz','2026/01/01 00:00:00.000, 1695, 2100','2026/01/01 00:00:01.000, 1710, 2100') | Set-Content "$d/clocks.csv"
        [ordered]@{ meta = [ordered]@{ driver_version='580.97'; gpu='synthetic'; clocks_max_sm_mhz=2100 } } | ConvertTo-Json -Depth 3 | Set-Content "$d/results.json"
        Set-Content "$d/raw.txt" "synthetic"
        $d
    }
    $fail = @()
    function Expect([string]$case, [string]$dir, [string]$problem) {
        $p = @(Get-RecordProblems $dir)
        if ($problem) { if (!($p -match [regex]::Escape($problem))) { $script:fail += "$case was not rejected for '$problem': $($p -join '; ')" } }
        elseif ($p) { $script:fail += "$case was rejected: $($p -join '; ')" }
    }
    try {
        Expect 'complete record' (New-Record 'good') ''
        $d = New-Record 'no-driver'; $j = Get-Content -Raw "$d/results.json" | ConvertFrom-Json; $j.meta.driver_version = ''; $j | ConvertTo-Json -Depth 3 | Set-Content "$d/results.json"
        Expect 'record without driver' $d 'no driver version'
        $d = New-Record 'no-clocks'; Set-Content "$d/clocks.csv" 'timestamp,clocks_sm_mhz,clocks_max_sm_mhz'
        Expect 'record without clock samples' $d 'no clock samples'
        $d = New-Record 'no-max-clock'; $j = Get-Content -Raw "$d/results.json" | ConvertFrom-Json; $j.meta.PSObject.Properties.Remove('clocks_max_sm_mhz'); $j | ConvertTo-Json -Depth 3 | Set-Content "$d/results.json"
        Expect 'record without maximum clock' $d 'no maximum clock'
        $d = New-Record 'no-rows'; Import-Csv "$d/windows.csv" | Where-Object { $_.variant -ne 'bf16' } | Export-Csv "$d/windows.csv" -NoTypeInformation
        Expect 'record without bf16 rows' $d 'raw rows missing or short for 2048x4096x1024 bf16'
        $d = New-Record 'short-rows'; Import-Csv "$d/windows.csv" | Select-Object -SkipLast 1 | Export-Csv "$d/windows.csv" -NoTypeInformation
        Expect 'record with a missing window' $d 'raw rows missing or short'
        $d = New-Record 'zero-ns'; Import-Csv "$d/windows.csv" | ForEach-Object { $_.ns = 0; $_ } | Export-Csv "$d/windows.csv" -NoTypeInformation
        Expect 'record with zero times' $d 'raw rows missing or short'
        $d = New-Record 'garbage'; Import-Csv "$d/windows.csv" | ForEach-Object { $_.ns = 'abc'; $_ } | Export-Csv "$d/windows.csv" -NoTypeInformation
        Expect 'record with text for times' $d 'raw rows missing or short'
        $d = New-Record 'no-raw'; Remove-Item "$d/raw.txt"
        Expect 'record without raw.txt' $d 'missing file raw.txt'
        $d = New-Record 'empty'; Remove-Item "$d/windows.csv"
        Expect 'record without windows file' $d 'missing file windows.csv'
    } finally { Remove-Item -Recurse -Force $base }
    if ($fail) { $fail | ForEach-Object { Write-Error $_ -ErrorAction Continue }; exit 1 }
    Write-Host 'gemm_bench self-test passed: 1 complete record accepted, 9 incomplete records rejected for the stated reason'
    return
}
if ($Validate) {
    $p = @(Get-RecordProblems $Validate)
    if ($p) { throw "Record rejected: $($p -join '; ')" }
    Write-Host 'Record complete'
    return
}
if ($Summary) { Write-Estimate $Summary; return }

$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (!$smi) { throw 'No NVIDIA driver found (nvidia-smi is missing). This benchmark needs a CUDA GPU.' }
$gpu = @(& nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,clocks.sm,clocks.max.sm,power.draw,temperature.gpu,power.limit --format=csv,noheader,nounits 2>&1)
if ($LASTEXITCODE -or !$gpu.Count -or "$gpu" -match 'failed|error|No devices') { throw "No usable NVIDIA GPU: $gpu" }
$g = ($gpu[0] -split ',\s*')
$found = Resolve-Path -LiteralPath $Cuda -ErrorAction SilentlyContinue
if (!$found -or !(Test-Path -LiteralPath "$($found.Path)/bin/x86_64/cublas64_13.dll")) { throw "CUDA 13 toolkit not found at '$Cuda' (cublas64_13.dll missing). Set BLOODTORCH_CUDA or pass -Cuda." }
$cudaRoot = $found.Path
$names = 'bloodtorch-cpu','bloodtorch-cuda','bloodtorch-gpu','bloodtorch','check','torch_gpu'
if (Get-Process -Name $names -ErrorAction SilentlyContinue) { throw 'Competing bloodtorch process' }
$load = @(1..4 | ForEach-Object { Start-Sleep -Milliseconds 250; [int](& nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) })
if (($load | Measure-Object -Maximum).Maximum -ge 40) { throw "The GPU is busy (utilization $($load -join ',')%). Run this benchmark alone." }
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:LIB,$env:BLOOD_CC
$dir = (New-Item -ItemType Directory -Path "$root/runs/gemm-bench-$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
$b = (New-Item -ItemType Directory -Path "$dir/app").FullName
Copy-Item "$root/gpu/cuda.blood" $b
Copy-Item "$PSScriptRoot/gemm_bench.blood.txt" "$b/main.blood"
'Package { name: "bloodtorch", version: "0.0.1", entry: "bloodtorch.main", ffi: Ffi { symbols: ["cu*"], windows: Link { libs: ["cuda","cublas"] } } }' | Set-Content "$b/package.blood" -Encoding ascii
$meta = [ordered]@{
    smoke = [bool]$Smoke
    revision = git -C $root rev-parse HEAD
    dirty = [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
    gpu = $g[0]
    driver_version = $g[1]
    memory_total_mib = [int]$g[2]
    compute_cap = $g[3]
    clocks_sm_mhz_before = [int]$g[4]
    clocks_max_sm_mhz = [int]$g[5]
    power_draw_w_before = $g[6]
    temperature_c_before = [int]$g[7]
    power_limit_w = $g[8]
    gpu_load_before = $load
    # A count only: names and paths of other programs are private to the machine.
    other_compute_processes_before = @(& nvidia-smi --query-compute-apps=pid --format=csv,noheader).Count
    cuda_toolkit = (Split-Path $cudaRoot -Leaf)
    blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
    clang = ((& "$root/.tools/llvm/bin/clang-23.exe" --version) | Select-Object -First 1)
    os = [Environment]::OSVersion.VersionString
    cpu = (Get-CimInstance Win32_Processor).Name.Trim()
    program_sha256 = (Get-FileHash "$PSScriptRoot/gemm_bench.blood.txt").Hash
    sgemm = 'cublasSgemm_v2 with the default math mode: FP32 on the CUDA cores, no TF32'
    gemm_ex = 'cublasGemmEx, A and B CUDA_R_16BF, C CUDA_R_32F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT'
    layout = 'row-major C[m,n] = A[m,k]*B[k,n] as column-major C^T = B^T A^T, no transposes'
    data = 'synthetic, uniform in [-1,1), the FP32 operands are the BF16 values widened'
    timing_boundary = 'CUDA events around 50 back-to-back calls after a stream sync, stream sync after. Windows alternate fp32, bf16.'
    warmup_windows = $warmup
    sample_windows = $samples
    calls_per_window = 50
    guard = 'before timing the program asserts that the BF16 product agrees with the FP32 product within 1e-4 of the largest value'
}
$clockProc = $null
Push-Location $dir
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:Path"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$b;$cudaRoot\lib\x64;$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    Push-Location $b
    @('LIBRARY cublas64_13.dll','EXPORTS','cublasCreate_v2','cublasDestroy_v2','cublasSetStream_v2','cublasSgemm_v2','cublasSgemmStridedBatched','cublasGemmEx') | Set-Content cublas.def -Encoding ascii
    & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:cublas.def /out:cublas.lib | Out-Null
    if ($LASTEXITCODE) { throw 'cuBLAS import library failed' }
    & blood.exe build --release -o gemm-bench.exe | Out-Null
    if ($LASTEXITCODE) { throw 'GEMM bench build failed' }
    Pop-Location
    $env:Path = "$cudaRoot\bin\x86_64;$cudaRoot\bin;$env:Path"
    if (Get-Process -Name $names -ErrorAction SilentlyContinue) { throw 'Competing bloodtorch process' }
    # One clock sample every 250 ms while the program runs, from the driver.
    $clockProc = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits -lms 250' -RedirectStandardOutput "$dir/clocks.csv" -NoNewWindow -PassThru
    Start-Sleep -Milliseconds 600
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $lines = @(& "$b/gemm-bench.exe")
    if ($LASTEXITCODE) { throw "Benchmark exited with $LASTEXITCODE" }
    $meta.run_seconds = [math]::Round($watch.Elapsed.TotalSeconds,1)
    Start-Sleep -Milliseconds 600
} finally {
    if ($clockProc -and !$clockProc.HasExited) { Stop-Process -Id $clockProc.Id }
    while ((Get-Location).Path -ne $dir -and (Get-Location).Path -like "$dir*") { Pop-Location }
    Pop-Location
    $env:Path,$env:LIB,$env:BLOOD_CC = $old
}
@("timestamp,clocks_sm_mhz,clocks_max_sm_mhz,clocks_mem_mhz,power_w,temperature_c,utilization_pct") + @(Get-Content "$dir/clocks.csv" | Where-Object { $_.Trim() }) | Set-Content "$dir/clocks.csv"
$lines | Set-Content "$dir/raw.txt"
$windows = @(); $checks = @()
foreach ($line in $lines) {
    $f = $line -split ','
    if ($f[0] -eq 'window' -and $f.Count -eq 7) {
        $windows += [pscustomobject]@{ shape=$f[1]; variant=$f[2]; phase=$f[3]; window=[int]$f[4]; calls=[long]$f[5]; ns=[long]$f[6]; ns_per_call=[math]::Round([long]$f[6]/[long]$f[5]) }
    } elseif ($f[0] -eq 'check' -and $f.Count -eq 4) {
        $checks += [pscustomobject]@{ shape=$f[1]; largest=[double]$f[2]; largest_difference=[double]$f[3] }
    } elseif ($f[0] -eq 'device' -and $f.Count -ge 2) { $meta.cuda_device = ($f[1..($f.Count-1)] -join ',') }
    else { throw "Unexpected output line: $line" }
}
$windows | Export-Csv "$dir/windows.csv" -NoTypeInformation
$checks | Export-Csv "$dir/checks.csv" -NoTypeInformation
$meta.gpu_after = ((& nvidia-smi --query-gpu=memory.used,clocks.sm,power.draw,temperature.gpu --format=csv,noheader) -join ';')
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
[ordered]@{ meta=$meta; checks=$checks } | ConvertTo-Json -Depth 5 | Set-Content "$dir/results.json"
$problems = @(Get-RecordProblems $dir)
if ($problems) { throw "The record is incomplete: $($problems -join '; ')" }
Write-Host "gpu=$($meta.gpu) driver=$($meta.driver_version) windows=$($windows.Count) run_seconds=$($meta.run_seconds)$($Smoke ? ' SMOKE, not evidence' : '')"
Write-Estimate $dir
