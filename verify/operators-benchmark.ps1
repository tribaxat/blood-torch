#Requires -Version 7.4
# Timing of the CPU tensor operators against a plain scalar loop on the same
# fixtures. Not run in CI. Run it alone on an idle machine, after nothing else
# is building. It writes raw windows, warmups and metadata to a new folder in
# runs/ and makes no claim itself.
#
# What is measured: wall time of `reps` calls per window, from std.perf.now_ns
# inside the program. Allocation figures are bytes and counts requested from the
# heap by one call (std.perf.heap_bytes only counts up), not a live peak. Each
# call allocates its result and nothing else, so temporary bytes beyond the
# result are the difference to the result size in the fixture geometry.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
    throw 'Competing bloodtorch process'
}
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = (New-Item -ItemType Directory -Path "$root/runs/operators-bench-$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
'Package { name: "operators_bench", entry: "operators_bench.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [.Scheduler] }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
Copy-Item "$PSScriptRoot/operators-benchmark.blood.txt" "$dir/app/main.blood"
$meta = [ordered]@{
    revision = git -C $root rev-parse HEAD
    dirty = [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
    blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
    os = [Environment]::OSVersion.VersionString
    cpu = (Get-CimInstance Win32_Processor).Name.Trim()
    logical_cores = [Environment]::ProcessorCount
    memory_bytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    build = 'blood build --release, default CPU target; the instruction set of the 8-lane code was not inspected'
    clang = ((& "$root/.tools/llvm/bin/clang-23.exe" --version) | Select-Object -First 1)
    other_processes_before = @(Get-Process -Name blood,clang*,lld*,link,pwsh -ErrorAction SilentlyContinue | ForEach-Object { "$($_.ProcessName):$($_.Id)" })
    cpu_load_percent_before = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
    equality_check = 'the program asserts, per case and before timing, that the library result equals the loop result element for element'
    program_sha256 = (Get-FileHash "$PSScriptRoot/operators-benchmark.blood.txt").Hash
    operators_sha256 = (Get-FileHash "$root/operators.blood").Hash
    dtype = 'fp32'
    warmup_windows = 2
    sample_windows = 5
    timing_boundary = 'now_ns before and after the reps of one window, including result allocation and free'
}
Push-Location $dir
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    blood build operators_bench.main --release -o bench.exe | Out-Null
    if ($LASTEXITCODE) { throw 'Benchmark build failed' }
    if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
        throw 'Competing bloodtorch process'
    }
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $lines = @(./bench.exe)
    if ($LASTEXITCODE) { throw "Benchmark exited with $LASTEXITCODE" }
    $meta.run_seconds = [math]::Round($watch.Elapsed.TotalSeconds,1)
    $meta.other_processes_after = @(Get-Process -Name blood,clang*,lld*,link,pwsh -ErrorAction SilentlyContinue | ForEach-Object { "$($_.ProcessName):$($_.Id)" })
    $meta.cpu_load_percent_after = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
}
$lines | Set-Content "$dir/raw.txt"
$windows = @(); $allocs = @()
foreach ($line in $lines) {
    $f = $line -split ','
    if ($f[0] -eq 'window' -and $f.Count -eq 7) {
        $windows += [pscustomobject]@{ case=$f[1]; variant=$f[2]; phase=$f[3]; window=[int]$f[4]; reps=[long]$f[5]; ns=[long]$f[6]
            ns_per_call=[math]::Round([long]$f[6]/[long]$f[5]) }
    } elseif ($f[0] -eq 'alloc' -and $f.Count -eq 5) {
        $allocs += [pscustomobject]@{ case=$f[1]; variant=$f[2]; allocs=[long]$f[3]; bytes=[long]$f[4] }
    } elseif ($f[0] -ne 'sink') { throw "Unexpected output line: $line" }
}
# 13 cases... counted from the program: every case has 7 windows per variant and one allocation line each.
$cases = $windows.case | Sort-Object -Unique
foreach ($c in $cases) {
    foreach ($v in 'op','scalar') {
        $n = @($windows | Where-Object { $_.case -eq $c -and $_.variant -eq $v }).Count
        if ($n -ne 7) { throw "Missing windows for $c $v ($n)" }
        if (@($allocs | Where-Object { $_.case -eq $c -and $_.variant -eq $v }).Count -ne 1) { throw "Missing allocation for $c $v" }
    }
}
$windows | Export-Csv "$dir/windows.csv" -NoTypeInformation
$allocs | Export-Csv "$dir/allocations.csv" -NoTypeInformation
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
[ordered]@{ meta=$meta; windows=$windows; allocations=$allocs } | ConvertTo-Json -Depth 5 | Set-Content "$dir/results.json"
# Median of the sample windows per call, for a first look. Not a claim.
foreach ($c in $cases) {
    $m = @{}
    foreach ($v in 'op','scalar') {
        $x = @($windows | Where-Object { $_.case -eq $c -and $_.variant -eq $v -and $_.phase -eq 'sample' } | ForEach-Object ns_per_call | Sort-Object)
        $m[$v] = $x[2]
    }
    '{0,-34} op {1,12} ns  scalar {2,12} ns  scalar/op {3:N2}' -f $c,$m.op,$m.scalar,($m.scalar/$m.op)
}
Write-Host "run_seconds=$($meta.run_seconds)"
