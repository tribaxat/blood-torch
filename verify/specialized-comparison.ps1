#Requires -Version 7.4
# Issue 95. Run the original CPU comparison programs unmodified, alternating revisions.
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=Split-Path $PSScriptRoot
$gitExe=(Get-Command git.exe).Source
. "$root/scripts/windows.ps1"
if (git -C $root status --porcelain) {throw 'Run the comparison on a clean commit'}
$dir=(New-Item -ItemType Directory "$root/runs/specialized-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
New-Item -ItemType Directory "$dir/raw","$dir/fixtures" | Out-Null
$refs=[ordered]@{ baseline='1c0a091aeb5d60de78f2148207d5a9a63e9b4308'; historical='a488aa8399107b341180b286a24156ea59e2c9b2'; current=git -C $root rev-parse HEAD }
$labels=@($refs.Keys)
$cases=[ordered]@{ gpt_l2w64_r16_c32=10; gpt_l2w64_r16_c128=3; gpt_l2w64_r4_c512=2; gpt_l4w128_r8_c128=2 }
$cpu=Get-CimInstance Win32_Processor
$meta=[ordered]@{
    revisions=$refs; dirty=$false; started_utc=[datetime]::UtcNow.ToString('o')
    cpu=$cpu.Name.Trim(); physical_cores=$cpu.NumberOfCores; logical_cores=[Environment]::ProcessorCount
    os=[Environment]::OSVersion.VersionString; blood_threads=$env:BLOOD_THREADS
    power_plan=((powercfg /getactivescheme) -replace '^.*\((.*)\)\s*$','$1')
    blood=& "$root/.tools/bin/blood.exe" --version
    clang=(& "$root/.tools/llvm/bin/clang-23.exe" --version | Select-Object -First 1)
    build='blood build pytorch_cmp.main --release'; driver_sha256=(Get-FileHash $PSCommandPath).Hash
    rounds=3; warmups=2; samples=5; programs=[ordered]@{}
}
function Assert-ComparisonAlone {
    if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch,check,torch_gpu -ErrorAction SilentlyContinue) {
        throw 'Competing bloodtorch process'
    }
}
function Assert-ComparisonIdle($Case,$Config,$Round) {
    Assert-ComparisonAlone
    $deadline=[datetime]::UtcNow.AddSeconds(30)
    while ($true) {
        $values=@(1..4 | ForEach-Object {
            Start-Sleep -Milliseconds 250
            $load=(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
            if ($null -eq $load) { 'missing' } else { [int]$load }
        })
        [pscustomobject]@{case=$Case;config=$Config;round=$Round;cpu_load=$values -join ','} | Export-Csv "$dir/load.csv" -NoTypeInformation -Append
        if ('missing' -notin $values -and ($values | Measure-Object -Maximum).Maximum -lt 25) {return}
        if ([datetime]::UtcNow -ge $deadline) {throw "CPU busy for $Case $Config in round $Round ($values)"}
        Start-Sleep -Seconds 2
    }
}
function Build-ComparisonRevision($Label) {
    $rev=$refs[$Label]
    $stage=(New-Item -ItemType Directory "$dir/$Label").FullName
    New-Item -ItemType Directory "$stage/lib","$stage/app" | Out-Null
    $files=@(& $gitExe -C $root ls-tree --name-only $rev | Where-Object { $_ -like '*.blood' -and $_ -ne 'workspace.blood' -and $_ -notmatch '^checks|_tests' })
    & $gitExe -C $root archive --format=zip -o "$stage/source.zip" $rev -- @files verify/pytorch-comparison.blood.txt
    [IO.Compression.ZipFile]::ExtractToDirectory("$stage/source.zip","$stage/source")
    Copy-Item "$stage/source/*.blood" "$stage/lib"
    Copy-Item "$stage/source/verify/pytorch-comparison.blood.txt" "$stage/app/main.blood"
    'Workspace { members: ["lib","app"] }' | Set-Content "$stage/workspace.blood"
    'Package { name: "pytorch_cmp", entry: "pytorch_cmp.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [.Scheduler] }] }' | Set-Content "$stage/app/package.blood"
    Push-Location $stage
    try {
        & "$root/.tools/bin/blood.exe" build pytorch_cmp.main --release -o bench.exe
        $meta.programs[$Label]=[ordered]@{source_sha256=(Get-FileHash app/main.blood).Hash; binary_sha256=(Get-FileHash bench.exe).Hash}
        foreach ($file in 'gpt','training','adamw','kernels') {
            $hash=(Get-FileHash "lib/$file.blood").Hash
            if ($Label -ne 'baseline' -and $hash -ne $meta.programs.baseline[$file]) {throw "Specialized source changed in $Label ($file)"}
            $meta.programs[$Label][$file]=$hash
        }
    } finally {Pop-Location}
}

Assert-ComparisonIdle setup cpu 0
$old=$env:Path,$env:BLOOD_CC,$env:LIB
try {
    $env:Path="$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC="$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB="$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    foreach ($label in $labels) { Build-ComparisonRevision $label }
    & "$dir/baseline/bench.exe" fixtures "$dir/fixtures"
} finally { $env:Path,$env:BLOOD_CC,$env:LIB=$old }
$meta | ConvertTo-Json -Depth 5 | Set-Content "$dir/environment.json"
$fixtures=@(Get-ChildItem "$dir/fixtures" -File | Sort-Object Name | ForEach-Object {
    [pscustomobject]@{file=$_.Name;bytes=$_.Length;sha256=(Get-FileHash $_.FullName).Hash.ToLower()}
})
$fixtures | Export-Csv "$dir/fixtures.csv" -NoTypeInformation
$prior=Import-Csv "$root/benchmarks/pytorch-comparison-87-90/run-2/fixtures.csv"
if ($fixtures.Count -ne 38 -or (Compare-Object $prior $fixtures -Property file,bytes,sha256)) {throw 'Fixture mismatch'}
$hashes=@{}
$seq=0
foreach ($round in 1..3) {
    $job=0
    foreach ($case in $cases.Keys) {
        foreach ($config in '1','all') {
            Assert-ComparisonIdle $case $config $round
            foreach ($offset in 0..2) {
                $label=$labels[($job+$round-1+$offset)%3]
                $seq++
                $id='{0:D3}-{1}-{2}-{3}-r{4}' -f $seq,$label,$case,$config,$round
                $out=(New-Item -ItemType Directory "$dir/$id").FullName
                $argv=@('time',"$dir/fixtures",$out,$case,$config,'full')
                if ($label -ne 'baseline') { $argv+=$cpu.NumberOfCores }
                Assert-ComparisonAlone
                & "$dir/$label/bench.exe" @argv > "$dir/raw/$id.txt" 2> "$dir/$id.err"
                $lines=Get-Content "$dir/raw/$id.txt"
                $groups=if ($config -eq '1'){1} elseif($case -like '*_r4_*'){4}else{8}
                $sink = @($lines -match '^sink,')
                if ($lines -notcontains "info,$case,threads_specialized,$groups" -or
                    $lines -notcontains "info,$case,threads_composed,1" -or $lines.Count -ne 17 -or
                    $sink.Count -ne 1 -or $sink[0] -notmatch '^sink,([-+0-9.eE]+)$' -or
                    ![float]::IsFinite([float]$Matches[1])) {throw "Unexpected output from $id"}
                $rows=@($lines -match '^window,' | ConvertFrom-Csv -Header type,case,variant,phase,window,reps,ns)
                foreach ($variant in 'specialized','composed') {
                    $set=@($rows | Where-Object variant -eq $variant)
                    if (($set.window -join ',') -ne '0,1,2,3,4,5,6' -or
                        ($set.phase -join ',') -ne 'warmup,warmup,sample,sample,sample,sample,sample' -or
                        ($set | Where-Object { $_.case -ne $case -or [int]$_.reps -ne $cases[$case] -or [long]$_.ns -le 0 })) {
                        throw "Incomplete windows from $id $variant"
                    }
                }
                foreach ($part in 'grad','scalars') {
                    $name="$case.specialized.$part.f32"
                    $expected=if ($part -eq 'grad') { (Get-Item "$dir/fixtures/$case.weights.f32").Length } else {32}
                    if ((Get-Item "$out/$name").Length -ne $expected) {throw "Wrong output size at $id for $name"}
                    if ($part -eq 'scalars') {
                        $bytes=[IO.File]::ReadAllBytes("$out/$name")
                        $values=foreach ($i in 0..7) {
                            $x=[BitConverter]::ToSingle($bytes,4*$i)
                            if (![float]::IsFinite($x) -or $x -le 0) {throw "Invalid scalar at $id"}
                            $x
                        }
                        [pscustomobject]@{run=$id; losses=$values[0,2,4,6] -join ','; norms=$values[1,3,5,7] -join ','} |
                            Export-Csv "$dir/scalars.csv" -NoTypeInformation -Append
                    }
                    $hash=(Get-FileHash "$out/$name").Hash
                    $key="$config/$name"
                    if ($hashes.ContainsKey($key) -and $hashes[$key] -ne $hash) {throw "Specialized $part mismatch at $id"}
                    $hashes[$key]=$hash
                    [pscustomobject]@{run=$id;name=$name;sha256=$hash} | Export-Csv "$dir/checks.csv" -NoTypeInformation -Append
                }
                $rows | Select-Object @{n='sequence';e={$seq}},@{n='revision';e={$label}},@{n='round';e={$round}},@{n='config';e={$config}},case,variant,phase,window,reps,ns |
                    Export-Csv "$dir/windows.csv" -NoTypeInformation -Append
            }
            $job++
            Write-Host "Round $round $case $config complete"
        }
    }
}
if ($seq -ne 72 -or (git -C $root rev-parse HEAD) -ne $refs.current -or (git -C $root status --porcelain)) {throw 'Incomplete run or changed tree'}
$meta.finished_utc=[datetime]::UtcNow.ToString('o')
$meta | ConvertTo-Json -Depth 5 | Set-Content "$dir/environment.json"
Write-Host 'All 72 processes matched specialized outputs'
