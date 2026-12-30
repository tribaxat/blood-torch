#Requires -Version 7.4
# Matched time and peak allocation of one training update: the specialized CPU trainer
# (gradient + AdamW.update, one thread) against the same update written with the tape, layers,
# ParamSet and Optimizer (gpt_tape.blood), and both again with the rows split into 8 task groups
# (parallel_gradient, GptTape.parallel_backward). Not run in CI. Run it alone on an idle machine, after
# nothing else is building. It writes raw windows, warmups, hashes and metadata to a new folder in
# runs/ and makes no claim itself.
#
# What is measured: wall time of `updates` successive updates per window, from std.perf.now_ns
# inside the program, tape and gradient buffers included, input and batch generation excluded.
# Windows rotate which variant goes first. Before any timing the program compares the first update of
# spec and comp from equal weights, and the first gradient of comp8 with comp's, and stops if the loss,
# a gradient or the weights differ beyond the stated bounds.
# Allocation: `alloc` is bytes and calls requested from the heap by one warm update (the counter only counts
# up, so this is traffic, not a live peak). The counter sees only the calling thread, so spec8 and comp8 have none. `peak` is the peak resident size of a process that ran only one
# trainer, read inside the process (std.perf.peak_rss_bytes), with the resident size after setup beside it.
# That includes the program and the weights, and is repeated per process; compare the two trainers by the
# growth over the setup figure.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
    throw 'Competing bloodtorch process'
}
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = (New-Item -ItemType Directory -Path "$root/runs/gpt-bench-$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
'Package { name: "gpt_bench", entry: "gpt_bench.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [.Scheduler] }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
Copy-Item "$PSScriptRoot/gpt-benchmark.blood.txt" "$dir/app/main.blood"
$sources = 'gpt_tape','attention_ops','layers','tape','tape_ops','tape_views','views','operators','optimizers','adamw','kernels','attention','gpt','training'
$meta = [ordered]@{
    revision = git -C $root rev-parse HEAD
    dirty = [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
    blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
    os = [Environment]::OSVersion.VersionString
    cpu = (Get-CimInstance Win32_Processor).Name.Trim()
    logical_cores = [Environment]::ProcessorCount
    memory_bytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    build = 'blood build --release, default CPU target; spec and comp on one thread, spec8 and comp8 split the rows into up to 8 task groups (task_groups per case) on std.tasks.PoolTasks; no GPU, no Python'
    task_groups = [ordered]@{}
    clang = ((& "$root/.tools/llvm/bin/clang-23.exe" --version) | Select-Object -First 1)
    other_processes_before = @(Get-Process -Name blood,clang*,lld*,link,pwsh -ErrorAction SilentlyContinue | ForEach-Object { "$($_.ProcessName):$($_.Id)" })
    cpu_load_percent_before = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
    equality_check = 'the program compares the first update of spec and comp from equal weights before timing: loss within 1e-5, every gradient within 1e-4 of the largest gradient of the same named parameter, as in the tests, weights not off by the largest weight; and the first loss and gradient of comp8 with those of comp by the same loss and gradient bounds; it stops (assert) otherwise'
    program_sha256 = (Get-FileHash "$PSScriptRoot/gpt-benchmark.blood.txt").Hash
    source_sha256 = [ordered]@{}
    dtype = 'fp32'
    warmup_windows = 2
    sample_windows = 5
    timing_boundary = 'now_ns before and after the updates of one window: forward, loss, backward, clipping and AdamW, tape allocation and release; not the batch or weight setup'
    peak_boundary = 'one process per variant and case: spec and comp are set up as before, the named variant trains one of them, peak resident bytes after 7 updates, and resident bytes after setup; two processes each'
}
foreach ($s in $sources) { $meta.source_sha256[$s] = (Get-FileHash "$root/$s.blood").Hash }
Push-Location $dir
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    blood build gpt_bench.main --release -o bench.exe | Out-Null
    if ($LASTEXITCODE) { throw 'Benchmark build failed' }
    if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
        throw 'Competing bloodtorch process'
    }
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $lines = @(./bench.exe)
    if ($LASTEXITCODE) { throw "Benchmark exited with $LASTEXITCODE" }
    $peakLines = @()
    foreach ($case in 0..2) {
        foreach ($round in 1..2) {
            foreach ($mode in 'peak-spec','peak-comp','peak-spec8','peak-comp8') {
                $peakLines += @(./bench.exe $mode $case)
                if ($LASTEXITCODE) { throw "Peak run $mode $case exited with $LASTEXITCODE" }
            }
        }
    }
    $meta.run_seconds = [math]::Round($watch.Elapsed.TotalSeconds,1)
    $meta.other_processes_after = @(Get-Process -Name blood,clang*,lld*,link,pwsh -ErrorAction SilentlyContinue | ForEach-Object { "$($_.ProcessName):$($_.Id)" })
    $meta.cpu_load_percent_after = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
}
$lines | Set-Content "$dir/raw.txt"
$peakLines | Set-Content "$dir/raw-peak.txt"
$windows = @(); $allocs = @(); $peaks = @(); $hashes = @(); $checks = @(); $stages = @()
foreach ($line in $lines) {
    $f = $line -split ','
    if ($f[0] -eq 'window' -and $f.Count -eq 7) {
        $windows += [pscustomobject]@{ case=$f[1]; variant=$f[2]; phase=$f[3]; window=[int]$f[4]; updates=[long]$f[5]; ns=[long]$f[6]
            ns_per_update=[math]::Round([long]$f[6]/[long]$f[5]) }
    } elseif ($f[0] -eq 'alloc' -and $f.Count -eq 5) {
        $allocs += [pscustomobject]@{ case=$f[1]; variant=$f[2]; allocs=[long]$f[3]; bytes=[long]$f[4] }
    } elseif ($f[0] -eq 'stage' -and $f.Count -eq 6) {
        $stages += [pscustomobject]@{ case=$f[1]; stage=$f[2]; nodes=[long]$f[3]; allocs=[long]$f[4]; bytes=[long]$f[5] }
    } elseif ($f[0] -eq 'hash' -and $f.Count -eq 3) {
        $hashes += [pscustomobject]@{ name=$f[1]; fnv1a64=$f[2] }
    } elseif ($f[0] -eq 'check' -and $f.Count -eq 4) {
        $checks += [pscustomobject]@{ case=$f[1]; what=$f[2]; value=[double]$f[3] }
    } elseif ($f[0] -eq 'pool' -and $f.Count -eq 2) {
        $meta.pool_width = [long]$f[1]
    } elseif ($f[0] -eq 'groups' -and $f.Count -eq 3) {
        $meta.task_groups[$f[1]] = [long]$f[2]
    } elseif ($f[0] -ne 'sink') { throw "Unexpected output line: $line" }
}
if (-not $meta.Contains('pool_width')) { throw 'Missing pool width' }
if ($meta.pool_width -lt 2) { throw "Pool width $($meta.pool_width): spec8 and comp8 would run on one thread" }
foreach ($line in $peakLines) {
    $f = $line -split ','
    if ($f[0] -eq 'peak' -and $f.Count -eq 5) {
        $peaks += [pscustomobject]@{ case=$f[1]; variant=$f[2]; rss_after_setup=[long]$f[3]; peak_rss=[long]$f[4] }
    } elseif ($f[0] -ne 'sink') { throw "Unexpected output line: $line" }
}
# Every case has 7 windows and two peak lines per variant, one allocation line for spec and comp, five checks and a group count.
$variants = 'spec','comp','spec8','comp8'
$cases = $windows.case | Sort-Object -Unique
if (@($cases).Count -ne 3) { throw "Expected 3 cases, got $(@($cases).Count)" }
if ($stages.Count -ne 9) { throw "Expected nine stage records, got $($stages.Count)" }
foreach ($c in $cases) {
    if (@($stages | Where-Object case -eq $c | Select-Object -ExpandProperty nodes -Unique).Count -ne 1) {
        throw "Inconsistent node counts for $c"
    }
    foreach ($stage in 'forward','backward','optimizer') {
        $rows = @($stages | Where-Object { $_.case -eq $c -and $_.stage -eq $stage })
        if ($rows.Count -ne 1 -or $rows[0].nodes -le 0 -or $rows[0].allocs -le 0 -or $rows[0].bytes -le 0) {
            throw "Invalid stage counters for $c $stage"
        }
    }
    foreach ($v in $variants) {
        $n = @($windows | Where-Object { $_.case -eq $c -and $_.variant -eq $v }).Count
        if ($n -ne 7) { throw "Missing windows for $c $v ($n)" }
        if (@($allocs | Where-Object { $_.case -eq $c -and $_.variant -eq $v }).Count -ne [int]($v -in 'spec','comp')) { throw "Wrong allocation records for $c $v" }
        if (@($peaks | Where-Object { $_.case -eq $c -and $_.variant -eq $v }).Count -ne 2) { throw "Missing peaks for $c $v" }
    }
    if (@($checks | Where-Object { $_.case -eq $c }).Count -ne 5) { throw "Missing equality check for $c" }
    if (-not $meta.task_groups.Contains($c) -or $meta.task_groups[$c] -lt 2) { throw "Missing or single task group count for $c" }
}
$windows | Export-Csv "$dir/windows.csv" -NoTypeInformation
$stages | Export-Csv "$dir/stages.csv" -NoTypeInformation
$allocs | Export-Csv "$dir/allocations.csv" -NoTypeInformation
$peaks | Export-Csv "$dir/peaks.csv" -NoTypeInformation
$hashes | Export-Csv "$dir/hashes.csv" -NoTypeInformation
$checks | Export-Csv "$dir/checks.csv" -NoTypeInformation
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
[ordered]@{ meta=$meta; windows=$windows; allocations=$allocs; peaks=$peaks; hashes=$hashes; checks=$checks } | ConvertTo-Json -Depth 5 | Set-Content "$dir/results.json"
# Median of the sample windows per update, for a first look. Not a claim.
foreach ($c in $cases) {
    $m = @{}
    foreach ($v in $variants) {
        $x = @($windows | Where-Object { $_.case -eq $c -and $_.variant -eq $v -and $_.phase -eq 'sample' } | ForEach-Object ns_per_update | Sort-Object)
        $m[$v] = $x[2]
    }
    '{0,-34} spec {1,12} ns  comp {2,12} ns  comp/spec {3:N2}  spec8 {4,12} ns  comp8 {5,12} ns  comp8/spec8 {6:N2}' -f $c,$m.spec,$m.comp,($m.comp/$m.spec),$m.spec8,$m.comp8,($m.comp8/$m.spec8)
}
Write-Host "run_seconds=$($meta.run_seconds)"
