#Requires -Version 7.4
# Runs the BloodTorch v0.5 tensor API and PyTorch on the same cases and the same fixture files
# (protocol: docs/pytorch-comparison.md). Not run in CI. Optional: it needs the PyTorch reference
# environment and, for the CUDA cases, an NVIDIA GPU. Run it alone on an idle machine.
#
# It builds the two BloodTorch programs, writes the fixtures, checks every case against PyTorch
# before any timing, then times each case in separate processes, alternating which side goes first
# in each round. It writes raw output, windows, checks and the environment to a new folder in runs/
# and computes no estimate: verify/pytorch-comparison-report.ps1 turns the folder into the table.
#
# -Smoke runs every case with one warmup window, two sample windows, one call per window and one
# round. It proves the scripts work. Its folder is marked NOT-FOR-PUBLICATION.txt and carries no claim.
param(
    [switch]$Smoke,
    [int]$Rounds = 3,
    [switch]$NoCuda,
    [string]$ReferencePython = "$PSScriptRoot\..\.tools\torch-reference\Scripts\python.exe",
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" })
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
if ($Smoke) { $Rounds = 1 }
if ($Rounds -lt 1) { throw 'Rounds must be at least 1' }
if (!$Smoke -and $Rounds -ne 3) { throw 'The protocol fixes 3 rounds. Change docs/pytorch-comparison.md first, or use -Smoke.' }
$scale = if ($Smoke) { 'smoke' } else { 'full' }
$python = (Resolve-Path -LiteralPath $ReferencePython -ErrorAction Stop).Path
. "$root/scripts/windows.ps1"
. "$PSScriptRoot/pytorch-comparison-plan.ps1"
$tree = Get-ComparisonTree $root -Smoke:$Smoke

# ---------------------------------------------------------------- guards
$names = 'bloodtorch-cpu','bloodtorch-cuda','bloodtorch-gpu','bloodtorch','check','torch_gpu'
function Assert-Alone {
    if (Get-Process -Name $names -ErrorAction SilentlyContinue) { throw "Competing bloodtorch process: $((Get-Process -Name $names -ErrorAction SilentlyContinue | ForEach-Object { "$($_.Name) $($_.Id)" }) -join ", ")" }
}
# Busy means CPU load of 25% or more in any of four samples 250 ms apart, or GPU utilization of 40% or more.
# The process this run started last can leave a few seconds of load behind (a compiled PyTorch case most of
# all), so a busy set of samples is taken again every 2 s for up to 30 s. The run stops only if none is quiet.
function Get-CpuLoad {
    1..4 | ForEach-Object {
        Start-Sleep -Milliseconds 250
        $value = try { (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average } catch { $null }
        if ($null -eq $value) { 'missing' } else { [int]$value }
    }
}
function Get-GpuLoad {
    1..4 | ForEach-Object {
        Start-Sleep -Milliseconds 250
        $value = & nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits
        if ($LASTEXITCODE -or $null -eq $value) { 'missing' } else { "$value".Trim() }
    }
}
$script:idleRetries = 0
function Wait-Quiet([scriptblock]$Sample, [int]$Limit) {
    $deadline = [datetime]::UtcNow.AddSeconds(30)
    $load = & $Sample
    while (!(Test-ComparisonLoad $load $Limit) -and [datetime]::UtcNow -lt $deadline) {
        Write-Host "Retrying load guard (limit $Limit, readings $($load -join ','))"
        $script:idleRetries++
        Start-Sleep -Seconds 2
        $load = & $Sample
    }
    $load
}
function Assert-Idle([bool]$Gpu) {
    Assert-Alone
    $cpu = Wait-Quiet { Get-CpuLoad } 25
    if (!(Test-ComparisonLoad $cpu 25)) {
        if ($Smoke) { Write-Warning "CPU idle check failed ($($cpu -join ',')%). A smoke run goes on. A measured run would stop." } else { throw "CPU idle check failed ($($cpu -join ',')%) for 30 s. Run this benchmark alone." }
    }
    if ($Gpu) {
        $load = Wait-Quiet { Get-GpuLoad } 40
        if (!(Test-ComparisonLoad $load 40)) { throw "GPU idle check failed (utilization $($load -join ',')%) for 30 s. Run this benchmark alone." }
    }
}
$haveCuda = !$NoCuda
if ($haveCuda) {
    if (!(Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw 'No NVIDIA driver found (nvidia-smi is missing). Use -NoCuda for the CPU cases only.' }
    $gpu = @(& nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,compute_cap,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1)
    if ($LASTEXITCODE -or !$gpu.Count -or "$gpu" -match 'failed|error|No devices') { throw "No usable NVIDIA GPU: $gpu" }
    $found = Resolve-Path -LiteralPath $Cuda -ErrorAction SilentlyContinue
    if (!$found -or !(Test-Path -LiteralPath "$($found.Path)/bin/x86_64/cublas64_13.dll")) { throw "CUDA 13 toolkit not found at '$Cuda' (cublas64_13.dll missing). Set BLOODTORCH_CUDA or pass -Cuda." }
    $cudaRoot = $found.Path
}
Assert-Idle $haveCuda

$dir = (New-Item -ItemType Directory -Path "$root/runs/pytorch-comparison-$(if ($Smoke) { 'smoke-' })$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
if ($Smoke) { 'Smoke run: it shows that the scripts work. Its numbers are not for publication.' | Set-Content "$dir/NOT-FOR-PUBLICATION.txt" }
New-Item -ItemType Directory -Path "$dir/raw","$dir/fixtures","$dir/out/1","$dir/out/all","$dir/out/device","$dir/inductor-cache" | Out-Null

# ---------------------------------------------------------------- build the BloodTorch programs
$oldEnv = $env:Path,$env:BLOOD_CC,$env:LIB
function Build-Program([string]$Name, [string]$Source, [bool]$WithCuda) {
    $b = "$dir/build-$Name"
    New-Item -ItemType Directory -Path "$b/lib","$b/app" | Out-Null
    if ($WithCuda) {
        Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -notin 'workspace.blood','package.blood','checks.blood' -and $_.Name -notlike '*_tests.blood' } | Copy-Item -Destination "$b/lib"
        Get-ChildItem "$root/gpu/*.blood" -File | Where-Object { $_.Name -notin 'main.blood','package.blood' } | Copy-Item -Destination "$b/lib"
        Get-Content "$root/gpu/package.blood" | Where-Object { $_ -notmatch 'entry:' } | Set-Content "$b/lib/package.blood" -Encoding ascii
        "Package { name: `"$Name`", entry: `"$Name.main`", deps: [Dep { name: `"bloodtorch`", source: .Path { path: `"../lib`" }, caps: [.Scheduler], allow_ffi: true }] }" | Set-Content "$b/app/package.blood" -Encoding ascii
    } else {
        Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$b/lib"
        "Package { name: `"$Name`", entry: `"$Name.main`", deps: [Dep { name: `"bloodtorch`", source: .Path { path: `"../lib`" }, caps: [.Scheduler] }] }" | Set-Content "$b/app/package.blood" -Encoding ascii
    }
    'Workspace { members: ["lib","app"] }' | Set-Content "$b/workspace.blood" -Encoding ascii
    Copy-Item "$PSScriptRoot/$Source" "$b/app/main.blood"
    Push-Location $b
    try {
        $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$(if ($WithCuda) { "$cudaRoot/bin/x86_64;$cudaRoot/bin;" })$env:WINDIR/System32"
        $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
        $env:LIB = "$(if ($WithCuda) { "$b;$cudaRoot\lib\x64;" })$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$($oldEnv[2])"
        if ($WithCuda) {
            @('LIBRARY cublas64_13.dll','EXPORTS','cublasCreate_v2','cublasDestroy_v2','cublasSetStream_v2','cublasSgemm_v2','cublasSgemmStridedBatched') | Set-Content cublas.def -Encoding ascii
            & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:cublas.def /out:cublas.lib | Out-Null
            if ($LASTEXITCODE) { throw 'Could not create the cuBLAS import library' }
            & "$root/.tools/bin/blood.exe" check | Out-Null
            if ($LASTEXITCODE) { throw "blood check failed for $Name" }
        }
        & "$root/.tools/bin/blood.exe" build "$Name.main" --release -o bench.exe | Out-Null
        if ($LASTEXITCODE) { throw "Build of $Name failed" }
    } finally { Pop-Location; $env:Path,$env:BLOOD_CC,$env:LIB = $oldEnv }
    "$b/bench.exe"
}
$cpuExe = Build-Program 'pytorch_cmp' 'pytorch-comparison.blood.txt' $false
if ($haveCuda) { $cudaExe = Build-Program 'pytorch_cmp_cuda' 'pytorch-comparison-cuda.blood.txt' $true }

# ---------------------------------------------------------------- fixtures
& $cpuExe fixtures "$dir/fixtures" | Out-Null
if ($LASTEXITCODE) { throw 'Fixture generation failed' }
$fixtures = Get-ChildItem "$dir/fixtures" -File | Sort-Object Name | ForEach-Object {
    [pscustomobject]@{ file = $_.Name; bytes = $_.Length; sha256 = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower() } }
$fixtures | Export-Csv "$dir/fixtures.csv" -NoTypeInformation

# ---------------------------------------------------------------- cases
$jobs = @(Get-ComparisonPlan $haveCuda $Smoke)

# ---------------------------------------------------------------- running one side
$kit = Split-Path (Split-Path $sdk.FullName) -Parent
$compilerEnv = @{
    Path = "$msvc\bin\Hostx64\x64;$env:Path"
    INCLUDE = "$msvc\include;$kit\Include\$($sdk.Name)\ucrt;$kit\Include\$($sdk.Name)\um;$kit\Include\$($sdk.Name)\shared"
    LIB = "$msvc\lib\x64;$kit\Lib\$($sdk.Name)\ucrt\x64;$kit\Lib\$($sdk.Name)\um\x64"
    TORCHINDUCTOR_CACHE_DIR = "$dir/inductor-cache"
}
$counter = 0
# Workers of the BloodTorch _parallel operators (protocol version 2): the physical cores, recorded in environment.json.
$physicalCores = [int](Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum
if ($physicalCores -lt 1) { throw "Physical core count is $physicalCores" }

# Sample throughout each CUDA process, including its timed windows. The first reading
# replaces the separate pre-launch clock query. Drain both pipes while the process runs.
function Invoke-CudaSampled($Exe, $Arguments, $Job, $Side, $Round, $Log) {
    $options = [Diagnostics.ProcessStartInfo]::new((Get-Command nvidia-smi).Source)
    $options.Arguments = "-i 0 --query-gpu=timestamp,utilization.gpu,clocks.sm --format=csv,noheader,nounits -lms $($meta.gpu_sample_interval_ms)"
    $options.CreateNoWindow = $true
    $options.UseShellExecute = $false
    $options.RedirectStandardOutput = $true
    $options.RedirectStandardError = $true
    $child = [Diagnostics.ProcessStartInfo]::new($Exe)
    $child.UseShellExecute = $false
    $child.CreateNoWindow = $true
    $child.RedirectStandardOutput = $true
    $child.RedirectStandardError = $true
    foreach ($arg in $Arguments) { $child.ArgumentList.Add($arg) }
    $sampler = [Diagnostics.Process]::Start($options)
    try {
        $diagnostic = $sampler.StandardError.ReadToEndAsync()
        $initial = $sampler.StandardOutput.ReadLineAsync().WaitAsync([timespan]::FromSeconds(10)).GetAwaiter().GetResult()
        if ($initial -notmatch ',\s*(\d+)$') { throw "Invalid initial SM clock: $initial" }
        $infos.Add([pscustomobject]@{ side = $Side; phase = 'time'; round = $Round; config = $Job.config; case = $Job.case; name = 'gpu_sm_clock_mhz_at_start'; value = $Matches[1] })
        $stream = $sampler.StandardOutput.ReadToEndAsync()
        $process = [Diagnostics.Process]::Start($child)
        try {
            $stdout = $process.StandardOutput.ReadToEndAsync()
            $stderr = $process.StandardError.ReadToEndAsync()
            $process.WaitForExit()
            $start = $process.StartTime
            $end = $process.ExitTime
            $code = $process.ExitCode
        } finally { $process.Dispose() }
    } finally {
        $truncated = $sampler.HasExited
        if (!$truncated) { $sampler.Kill() }
        $sampler.WaitForExit()
        if ($diagnostic.Result) { $diagnostic.Result | Set-Content -NoNewline "$Log.sampler.stderr.txt" }
        $sampler.Dispose()
    }
    $stdout.Result | Set-Content -NoNewline $Log
    if ($stderr.Result) { $stderr.Result | Set-Content -NoNewline "$Log.stderr.txt" }
    $samples = $stream.Result -split '\r?\n' | Where-Object { $_ }
    $samples | Set-Content "$Log.activity.txt"
    if ($code) { throw "$Side time $($Job.case) exited with $code, see $Log" }
    if ($truncated) { throw "GPU sampler exited early for $Side $($Job.case) round $Round" }
    $count = $activity.Count
    foreach ($line in $samples) {
        $timestamp,$util,$clock = $line -split ',\s*'
        $time = [datetime]::ParseExact($timestamp,'yyyy/MM/dd HH:mm:ss.fff',[cultureinfo]::InvariantCulture)
        if ($time -ge $start -and $time -le $end) {
            $activity.Add([pscustomobject]@{ case = $Job.case; side = $Side; round = $Round; timestamp = $timestamp; utilization_pct = $util; sm_mhz = $clock })
        }
    }
    if ($activity.Count -eq $count) { throw "No in-process activity for $Side $($Job.case) round $Round" }
    $stdout.Result.TrimEnd() -split '\r?\n'
}

function Invoke-Side([string]$Side, [object]$Job, [string]$Mode, [int]$Round) {
    $script:counter++
    $log = "$dir/raw/{0:D4}-$Mode-$Side-$($Job.case)-$($Job.config)-r$Round.txt" -f $script:counter
    $out = "$dir/out/$($Job.config)"
    $cuda = $Job.device -eq 'cuda'
    $sideEnv = @{}
    if ($Side -eq 'bloodtorch') {
        if ($cuda) {
            $sideEnv.Path = "$cudaRoot/bin/x86_64;$cudaRoot/bin;$env:Path"
            $exe = $cudaExe
            $geometry = ($Job.case -split '_')[1]
            $name = $Job.case.Substring("cuda_${geometry}_".Length)
            $argv = @($Mode,"$dir/fixtures",$out,$geometry,$name,$scale)
        } else { $exe = $cpuExe; $argv = @($Mode,"$dir/fixtures",$out,$Job.case,$Job.config,$scale,$physicalCores) }
    } else {
        $exe = $python
        $argv = @('-B',"$PSScriptRoot/pytorch-comparison.py",$Mode,"$dir/fixtures",$out,$Job.case,$(if ($cuda) { 'all' } else { $Job.config }),$scale)
        foreach ($k in $compilerEnv.Keys) { $sideEnv[$k] = $compilerEnv[$k] }
        $sideEnv.CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $sideEnv.CUDA_VISIBLE_DEVICES = '0'
        $one = $Job.config -eq '1' -and !$cuda
        $sideEnv.OMP_NUM_THREADS = if ($one) { '1' } else { $null }
        $sideEnv.MKL_NUM_THREADS = if ($one) { '1' } else { $null }
    }
    Assert-Alone
    $saved = @{}
    foreach ($k in $sideEnv.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k,$sideEnv[$k]) }
    $err = "$log.stderr.txt"
    try {
        if ($cuda -and $Mode -eq 'time') { return Invoke-CudaSampled $exe $argv $Job $Side $Round $log }
        $lines = @(& $exe @argv 2>$err)
        $code = $LASTEXITCODE
    }
    finally { foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k,$saved[$k]) } }
    $lines | Set-Content $log
    if ($code) {
        Get-Content $err -Tail 12 | ForEach-Object { Write-Host $_ }
        throw "$Side $Mode $($Job.case) ($($Job.config)) exited with $code; output in raw/$(Split-Path $log -Leaf)"
    }
    if (!(Get-Item -LiteralPath $err).Length) { Remove-Item -LiteralPath $err }
    $lines
}

$windows = [System.Collections.Generic.List[object]]::new()
$checks = [System.Collections.Generic.List[object]]::new()
$unavailable = [System.Collections.Generic.List[object]]::new()
$activity = [System.Collections.Generic.List[object]]::new()
$infos = [System.Collections.Generic.List[object]]::new()
function Read-Lines($lines, [string]$Side, [object]$Job, [string]$Mode, [int]$Round) {
    foreach ($line in $lines) {
        $f = $line -split ','
        $case = if ($Job.device -eq 'cuda' -and $Side -eq 'bloodtorch' -and $f[0] -eq 'window') { "cuda_$($f[1])" } else { $f[1] }
        if ($f[0] -eq 'window' -and $f.Count -eq 7) {
            if ($case -ne $Job.case) { throw "Window for another case: $line" }
            $windows.Add([pscustomobject]@{ side = $Side; config = $Job.config; round = $Round; case = $case; variant = $f[2]; phase = $f[3]; window = [int]$f[4]
                reps = [long]$f[5]; ns = [long]$f[6]; ns_per_call = [math]::Round([long]$f[6]/[long]$f[5],1) })
        } elseif ($f[0] -eq 'check' -and $f.Count -eq 6) {
            if ($case -cne $Job.case) { throw "Check for another case: $line" }
            if ($f[5] -ne 'pass') { throw "Correctness check failed: $line (config $($Job.config))" }
            $checks.Add([pscustomobject]@{ side = $Side; phase = $Mode; round = $Round; config = $Job.config; case = $f[1]; what = $f[2]; value = $f[3]; bound = $f[4]; result = $f[5] })
        } elseif ($f[0] -eq 'unavailable' -and $f.Count -ge 4) {
            if ($case -cne $Job.case) { throw "Unavailable record for another case: $line" }
            $unavailable.Add([pscustomobject]@{ side = $Side; phase = $Mode; round = $Round; config = $Job.config; case = $f[1]; variant = $f[2]; reason = ($f[3..($f.Count-1)] -join ',') })
        } elseif ($f[0] -eq 'info') {
            if ($f[2] -in 'threads','threads_composed','threads_specialized','threads_composed_groups','workers_parallel' -and $case -cne $Job.case) {
                throw "Thread record for another case: $line"
            }
            $infos.Add([pscustomobject]@{ side = $Side; phase = $Mode; round = $Round; config = $Job.config; case = $f[1]; name = $f[2]; value = ($f[3..($f.Count-1)] -join ',') })
        } elseif ($f[0] -ne 'sink') { throw "Unexpected output line from ${Side}: $line" }
    }
}

# ---------------------------------------------------------------- environment record
# Use the same thread environment as the PyTorch 'all' jobs.
$oldOmp,$oldMkl = $env:OMP_NUM_THREADS,$env:MKL_NUM_THREADS
try {
    $env:OMP_NUM_THREADS = $null
    $env:MKL_NUM_THREADS = $null
    $versionLines = @(& $python -B "$PSScriptRoot/pytorch-comparison.py" versions 2>$null)
    if ($LASTEXITCODE) { throw 'The PyTorch environment does not start' }
} finally {
    $env:OMP_NUM_THREADS,$env:MKL_NUM_THREADS = $oldOmp,$oldMkl
}
$pt = @{}; foreach ($l in $versionLines) { $f = $l -split ','; $pt[$f[2]] = ($f[3..($f.Count-1)] -join ',') }
# cublasGetVersion of the cuBLAS DLL that BloodTorch loads, asked in a separate process with the same call as for PyTorch.
$cublasBlood = if ($haveCuda) {
    $dll = "$cudaRoot/bin/x86_64/cublas64_13.dll"
    $q = 'import ctypes,sys; l=ctypes.WinDLL(sys.argv[1]); h=ctypes.c_void_p(); v=ctypes.c_int(); assert l.cublasCreate_v2(ctypes.byref(h))==0 and l.cublasGetVersion_v2(h,ctypes.byref(v))==0; print(v.value)'
    $v = @(& $python -I -B -c $q $dll 2>$null)
    "$($v -join '') (file version $((Get-Item $dll).VersionInfo.FileVersion))"
}
$smiHeader = if ($haveCuda) { & nvidia-smi 2>$null | Select-String 'CUDA UMD Version|CUDA Version' | Select-Object -First 1 }
$meta = [ordered]@{
    protocol_version = 4
    cuda = $haveCuda
    plan = $jobs
    gpu_sample_interval_ms = 10
    smoke = [bool]$Smoke
    revision = $tree.revision
    dirty = $tree.dirty
    bloodtorch_version = ((Get-Content "$root/package.blood" | Select-String 'version:').Line -replace '.*"(.*)".*','$1')
    started_utc = [datetime]::UtcNow.ToString('o')
    os = [Environment]::OSVersion.VersionString
    cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
    physical_cores = $physicalCores
    logical_cores = [Environment]::ProcessorCount
    memory_bytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    power_plan = ((powercfg /getactivescheme) -replace '^.*\((.*)\)\s*$','$1')
    gpu = if ($haveCuda) { $gpu -join ';' } else { 'not used' }
    gpu_columns = 'name, driver_version, memory.total, memory.used, compute_cap, clocks.sm, clocks.max.sm, power.draw, temperature.gpu'
    driver_cuda_version = if ($smiHeader) { ($smiHeader.Line -replace '.*CUDA (UMD )?Version:\s*([0-9.]+).*','$2') } else { 'unknown' }
    cuda_toolkit_of_bloodtorch = if ($haveCuda) { Split-Path $cudaRoot -Leaf } else { 'not used' }
    cublas_of_bloodtorch = if ($haveCuda) { $cublasBlood } else { 'not used' }
    cublas_of_torch = $pt['cublas_version']
    mkl_library_of_torch = $pt['mkl_library']
    blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
    clang = ((& "$root/.tools/llvm/bin/clang-23.exe" --version) | Select-Object -First 1)
    msvc = (Split-Path $msvc -Leaf)
    windows_sdk = $sdk.Name
    msvc_cl_for_torch_compile = (& "$msvc\bin\Hostx64\x64\cl.exe" 2>&1 | Select-Object -First 1).ToString()
    python = $pt['python']
    torch = $pt['torch']
    torch_cuda = $pt['torch_cuda']
    cudnn = $pt['cudnn']
    triton = $pt['triton']
    torch_default_threads = $pt['default_threads']
    torch_mkl = $pt['mkl']
    torch_openmp = $pt['openmp']
    torch_float32_matmul_precision = $pt['matmul_precision']
    torch_tf32_matmul = $pt['tf32_matmul']
    parallel_workers = $physicalCores
    bloodtorch_variants = 'BloodTorch variant parallel (all only): the _parallel operator with workers = parallel_workers (the physical cores). Variant into (both settings): add_into, mul_into and sum_into into one result allocated before the windows, one thread, timing the call only. GPT variant composed_groups (all only, protocol version 4): GptTape.parallel_backward over min(rows, 8) task groups, then the Optimizer step of composed'
    thread_settings = 'one thread: BloodTorch operators and composed GPT as always, the specialized trainer with gradient() on one thread, PyTorch with torch.set_num_threads(1), set_num_interop_threads(1), OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1. all: BloodTorch operators and composed GPT unchanged on one thread, the specialized trainer with parallel_gradient over min(rows, 8) task groups, composed_groups with GptTape.parallel_backward over the same groups (protocol version 4), PyTorch with its default thread count (torch_default_threads)'
    blood_build = 'blood build --release, default CPU target; the PTX of CUDA is assembled by the driver'
    scale = $scale
    rounds = $Rounds
    warmup_windows = if ($Smoke) { 1 } else { 2 }
    sample_windows = if ($Smoke) { 2 } else { 5 }
    machine_guards = 'Check competing process names before each side. Sample CPU before each paired job and GPU for CUDA jobs. Four samples 250 ms apart must be below 25% CPU and 40% GPU. Retry every 2 s for up to 30 s. CPU load only warns during smoke.'
    compile_environment = 'MSVC cl on the path with INCLUDE and LIB set for the compiled PyTorch cases; TORCHINDUCTOR_CACHE_DIR inside the run folder'
    program_sha256 = [ordered]@{
        cpu = (Get-FileHash "$PSScriptRoot/pytorch-comparison.blood.txt").Hash
        cuda = (Get-FileHash "$PSScriptRoot/pytorch-comparison-cuda.blood.txt").Hash
        pytorch = (Get-FileHash "$PSScriptRoot/pytorch-comparison.py").Hash
        model_definition = (Get-FileHash "$PSScriptRoot/python_gpu.py").Hash
        plan_script = (Get-FileHash "$PSScriptRoot/pytorch-comparison-plan.ps1").Hash
        driver_script = (Get-FileHash $PSCommandPath).Hash
    }
    source_sha256 = [ordered]@{}
    cpu_load_percent_before = Get-CpuLoad
    other_processes_before = @(Get-Process -Name blood,clang*,lld*,link,pwsh,python* -ErrorAction SilentlyContinue | ForEach-Object { $_.ProcessName } | Sort-Object | Group-Object | ForEach-Object { "$($_.Name):$($_.Count)" })
}
foreach ($s in 'tensor','views','operators','params','tape','tape_ops','tape_views','layers','attention_ops','gpt_tape','optimizers','adamw','gpt','kernels','training') { $meta.source_sha256[$s] = (Get-FileHash "$root/$s.blood").Hash }
if ($haveCuda) { foreach ($s in 'tensor_cuda','tensor_cuda_tape') { $meta.source_sha256[$s] = (Get-FileHash "$root/gpu/$s.blood").Hash } }

# ---------------------------------------------------------------- correctness before any timing
[ordered]@{ meta = $meta } | ConvertTo-Json -Depth 8 | Set-Content "$dir/environment.json"
Write-Host "Checking $($jobs.Count) cases against PyTorch"
foreach ($j in $jobs) {
    Assert-Idle ($j.device -eq 'cuda')
    $l = Invoke-Side 'bloodtorch' $j 'check' 0
    Read-Lines $l 'bloodtorch' $j 'check' 0
    $l = Invoke-Side 'pytorch' $j 'check' 0
    Read-Lines $l 'pytorch' $j 'check' 0
}
Assert-ComparisonPlan $meta $checks $unavailable $windows $activity $infos -BeforeTiming
if (!$Smoke) { $null = Get-ComparisonTree $root -ExpectedRevision $tree.revision }
Write-Host "All $($checks.Count) correctness checks passed"

# ---------------------------------------------------------------- timing, alternating the side that goes first
$watch = [Diagnostics.Stopwatch]::StartNew()
for ($round = 1; $round -le $Rounds; $round++) {
    foreach ($j in $jobs) {
        Assert-Idle ($j.device -eq 'cuda')
        $order = if ((($round + [array]::IndexOf($jobs,$j)) % 2) -eq 1) { 'bloodtorch','pytorch' } else { 'pytorch','bloodtorch' }
        foreach ($side in $order) {
            $l = Invoke-Side $side $j 'time' $round
            Read-Lines $l $side $j 'time' $round
        }
    }
    Write-Host "Round $round of $Rounds done"
}
$meta.run_seconds = [math]::Round($watch.Elapsed.TotalSeconds,1)
$meta.cpu_load_percent_after = Get-CpuLoad
if ($haveCuda) { $meta.gpu_after = ((& nvidia-smi --query-gpu=memory.used,clocks.sm,power.draw,temperature.gpu --format=csv,noheader) -join ';') }
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
$meta.idle_guard_retries = $script:idleRetries

$activity | Export-Csv "$dir/gpu-activity.csv" -NoTypeInformation
$windows | Export-Csv "$dir/windows.csv" -NoTypeInformation
$checks | Export-Csv "$dir/checks.csv" -NoTypeInformation
$unavailable | Export-Csv "$dir/unavailable.csv" -NoTypeInformation
$infos | Export-Csv "$dir/info.csv" -NoTypeInformation
Assert-ComparisonPlan $meta $checks $unavailable $windows $activity $infos
if (!$Smoke) { $null = Get-ComparisonTree $root -ExpectedRevision $tree.revision }
[ordered]@{ meta = $meta } | ConvertTo-Json -Depth 8 | Set-Content "$dir/environment.json"
# The files BloodTorch wrote for the checks are large and reproducible from the fixtures.
Remove-Item "$dir/out" -Recurse -Force
Write-Host "windows=$($windows.Count) checks=$($checks.Count) unavailable=$($unavailable.Count) run_seconds=$($meta.run_seconds)"
if ($unavailable.Count) { $unavailable | Select-Object case,config,variant,reason -Unique | Format-Table -AutoSize -Wrap | Out-String | Write-Host }
if ($Smoke) { Write-Host 'Smoke run: not for publication.' }
Write-Host "Next: pwsh -NoProfile -File verify/pytorch-comparison-report.ps1 -Run runs/$(Split-Path $dir -Leaf)"
