#Requires -Version 7.4
# Times the Vulkan matrix products of vulkan/main.blood ("bench") and, when they are present, cuBLAS from the
# CUDA toolkit on the same shapes (verify/vulkan-cublas.blood.txt) and PyTorch on the same layouts
# (verify/vulkan-torch.py), on this PC's GPU. Not run in CI. Run it alone on an idle machine. It writes raw
# output, metadata and a joined table to a new folder in runs/ and makes no claim itself. The protocol is in
# docs/vulkan.md#timing-protocol. Vulkan and PyTorch are compared by the wall clock. cuBLAS keeps its own
# protocol: CUDA events over 20 products, one discarded round, plain row-major layouts and buffers that are not
# filled, which can make it faster, so no ratio to Vulkan is computed. Vulkan runs first and PyTorch last.
# On macOS, source setup-env.sh of the Vulkan SDK first. There is no cuBLAS there.
param(
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" }),
    [string]$TorchPython = $(if ($IsMacOS) { "$PSScriptRoot/../.tools/torch-mps/bin/python" } else { "$PSScriptRoot\..\.tools\torch-rocm\Scripts\python.exe" })
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
if (!$IsMacOS) { . "$root/scripts/windows.ps1" }
$dir = (New-Item -ItemType Directory -Path "$root/runs/vulkan-bench-$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
if ($IsMacOS) {
    $gpu = (system_profiler SPDisplaysDataType -json | ConvertFrom-Json).SPDisplaysDataType[0]
    $machine = [ordered]@{
        blood = ((& "$root/.tools/blood/blood" --version) -join ' ')
        os = "macOS $(sw_vers -productVersion) $(sw_vers -buildVersion)"
        cpu = "$(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.model)"
        gpus = @("$($gpu.sppci_model), $($gpu.sppci_cores) cores")
        memory_bytes = [long](sysctl -n hw.memsize)
        power_source = (pmset -g batt) -match 'AC Power' ? 'mains' : 'battery'
        power_mode = (pmset -g) -match 'lowpowermode\s+1' ? 'Low Power Mode' : 'Automatic'
    }
} else {
    $battery = Get-CimInstance -Namespace root/WMI -ClassName BatteryStatus -ErrorAction SilentlyContinue | Select-Object -First 1
    $mains = !$battery -or $battery.PowerOnline
    $overlay = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes')."ActiveOverlay$($mains ? 'Ac' : 'Dc')PowerScheme"
    $modes = @{ 'ded574b5-45a0-4f42-8737-46345c09c238' = 'Best performance'; '00000000-0000-0000-0000-000000000000' = 'Balanced'; '961cc777-2547-4f9d-8174-7d86181b8a7a' = 'Best power efficiency' }
    $machine = [ordered]@{
        blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
        os = [Environment]::OSVersion.VersionString
        cpu = (Get-CimInstance Win32_Processor).Name.Trim()
        gpus = @(Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name) driver $($_.DriverVersion)" })
        memory_bytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
        power_source = $mains ? 'mains' : 'battery'
        power_plan = (powercfg /getactivescheme) -replace '^.*\((.*)\).*$','$1'
        power_mode = $overlay ? ($modes[$overlay] ?? $overlay) : 'unknown'
    }
}
$meta = [ordered]@{
    revision = git -C $root rev-parse HEAD
    dirty = [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
}
$meta += $machine
$meta.program_sha256 = [ordered]@{}
foreach ($f in 'vulkan/vulkan.blood','vulkan/spirv.blood','vulkan/gemm_vk.blood','vulkan/main.blood','verify/vulkan-cublas.blood.txt','verify/vulkan-torch.py','gpu/cuda.blood') {
    $meta.program_sha256[$f] = (Get-FileHash "$root/$f").Hash
}
& pwsh -NoProfile -File "$root/vulkan/build.ps1"
if ($LASTEXITCODE) { throw 'Vulkan build failed' }
$vk = @(& "$root/bloodtorch-vulkan$($IsMacOS ? '' : '.exe')" bench)
if ($LASTEXITCODE) { throw "Vulkan bench exited with $LASTEXITCODE" }
$vk | Set-Content "$dir/raw-vulkan.txt"
$meta.vulkan_device = ($vk | Where-Object { $_ -like 'device *' } | Select-Object -First 1)
if (!$meta.vulkan_device) { throw "No Vulkan device: $($vk -join ' ')" }
$rows = foreach ($line in $vk | Where-Object { $_ -like 'bench,*' }) {
    $f = $line -split ','
    [pscustomobject][ordered]@{ case = $f[1]; shape = $f[2]; vulkan_ns = [double]$f[3]; vulkan_gflops = [math]::Round([double]$f[4],1); vulkan_wall_ns = [double]$f[5]
        cublas_ns = ''; cublas_gflops = ''; torch_wall_ns = ''; torch_gflops = ''; vulkan_over_torch = '' }
}
if (!$rows) { throw 'No Vulkan timings' }
$cudaRoot = Resolve-Path -LiteralPath $Cuda -ErrorAction SilentlyContinue
if ($cudaRoot) {
    $b = (New-Item -ItemType Directory -Path "$dir/cublas").FullName
    Copy-Item "$root/gpu/cuda.blood" $b
    Copy-Item "$PSScriptRoot/vulkan-cublas.blood.txt" "$b/main.blood"
    'Package { name: "bloodtorch", version: "0.0.1", entry: "bloodtorch.main", ffi: Ffi { symbols: ["cu*"], windows: Link { libs: ["cuda","cublas"] } } }' | Set-Content "$b/package.blood" -Encoding ascii
    $old = $env:Path,$env:LIB,$env:BLOOD_CC
    Push-Location $b
    try {
        $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:Path"
        $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
        $env:LIB = "$b;$cudaRoot\lib\x64;$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
        @('LIBRARY cublas64_13.dll','EXPORTS','cublasCreate_v2','cublasDestroy_v2','cublasSetStream_v2','cublasSgemm_v2','cublasSgemmStridedBatched') | Set-Content cublas.def -Encoding ascii
        & "$msvc\bin\Hostx64\x64\lib.exe" /nologo /machine:x64 /def:cublas.def /out:cublas.lib | Out-Null
        if ($LASTEXITCODE) { throw 'cuBLAS import library failed' }
        & blood.exe build --release -o cublas-bench.exe | Out-Null
        if ($LASTEXITCODE) { throw 'cuBLAS bench build failed' }
        $env:Path = "$cudaRoot\bin\x86_64;$cudaRoot\bin;$env:Path"
        $cb = @(./cublas-bench.exe)
        if ($LASTEXITCODE) { throw "cuBLAS bench exited with $LASTEXITCODE" }
    } finally {
        Pop-Location
        $env:Path,$env:LIB,$env:BLOOD_CC = $old
    }
    $cb | Set-Content "$dir/raw-cublas.txt"
    $byShape = @{}
    foreach ($line in $cb | Where-Object { $_ -like 'cublas,*' }) { $f = $line -split ','; $byShape[$f[1]] = $f }
    foreach ($r in $rows) {
        if (!$byShape.ContainsKey($r.shape)) { throw "No cuBLAS timing for $($r.shape)" }
        $f = $byShape[$r.shape]
        $r.cublas_ns = [double]$f[2]; $r.cublas_gflops = [math]::Round([double]$f[3],1)
    }
}
# The Vulkan results and the PyTorch output are kept when a PyTorch product misses the bound.
try {
    if ($PSBoundParameters.ContainsKey('TorchPython') -or (Test-Path -LiteralPath $TorchPython)) {
        $tb = @(& $TorchPython "$PSScriptRoot/vulkan-torch.py" | Tee-Object "$dir/raw-torch.txt")
        $meta.torch = [ordered]@{}
        foreach ($line in $tb | Where-Object { $_ -like 'env,*' }) { $f = $line -split ',',3; $meta.torch[$f[1]] = $f[2] }
        $byCase = @{}
        foreach ($line in $tb | Where-Object { $_ -like 'torch,*' }) { $f = $line -split ','; $byCase["$($f[1]),$($f[2])"] = $f }
        if ($byCase.Count -ne @($rows).Count) { throw 'The PyTorch cases differ from vk_bench_cases' }
        foreach ($r in $rows) {
            $f = $byCase["$($r.case),$($r.shape)"]
            if (!$f) { throw "No PyTorch timing for $($r.case)" }
            $r.torch_wall_ns = [double]$f[3]; $r.torch_gflops = [double]$f[4]
            $r.vulkan_over_torch = [math]::Round($r.vulkan_wall_ns/[double]$f[3],2)
        }
    }
} finally {
    $meta.finished_utc = [datetime]::UtcNow.ToString('o')
    $rows | Export-Csv "$dir/results.csv" -NoTypeInformation
    [ordered]@{ meta = $meta; rows = $rows } | ConvertTo-Json -Depth 5 | Set-Content "$dir/results.json"
}
$rows | Format-Table case,shape,vulkan_ns,cublas_ns,vulkan_wall_ns,torch_wall_ns,vulkan_over_torch -AutoSize | Out-String -Width 200 | Write-Host
