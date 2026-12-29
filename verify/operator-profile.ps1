#Requires -Version 7.4
# Local release profiles. Use the same competing-process guard as operators-benchmark.ps1.
param([ValidateSet('matmul','elementwise','thresholds')][string]$Suite='matmul')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=Split-Path $PSScriptRoot
. "$root/scripts/windows.ps1"
$dir=(New-Item -ItemType Directory "$root/runs/profile-$Suite-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
function Assert-ProfileAlone {
    if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
        throw 'Competing bloodtorch process'
    }
}
Assert-ProfileAlone
$source="$PSScriptRoot/profile-$Suite.blood.txt"
$cpu=Get-CimInstance Win32_Processor
$meta=[ordered]@{
    suite=$Suite; revision=git -C $root rev-parse HEAD; dirty=[bool](git -C $root status --porcelain)
    started_utc=[datetime]::UtcNow.ToString('o'); cpu=$cpu.Name; cores=$cpu.NumberOfCores
    os=[Environment]::OSVersion.VersionString; cpu_load_before=$cpu.LoadPercentage
    blood=& "$root/.tools/bin/blood.exe" --version; build='blood build --release'
    program_sha256=(Get-FileHash $source).Hash; operators_sha256=(Get-FileHash "$root/operators.blood").Hash
    driver_sha256=(Get-FileHash $PSCommandPath).Hash
}
$meta | ConvertTo-Json | Set-Content "$dir/environment.json"
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -notin 'workspace.blood','package.blood','checks.blood' -and $_.Name -notlike '*_tests.blood' } | Copy-Item -Destination $dir
'Workspace { members: ["."] }' | Set-Content "$dir/workspace.blood"
'Package { name: "bloodtorch", entry: "bloodtorch.main" }' | Set-Content "$dir/package.blood"
Copy-Item $source "$dir/main.blood"
$old=$env:Path,$env:BLOOD_CC,$env:LIB
Push-Location $dir
try {
    $env:Path="$root/.tools/bin;$root/.tools/llvm/bin;$env:Path"
    $env:BLOOD_CC="$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB="$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    blood build bloodtorch.main --release -o profile.exe
    Assert-ProfileAlone
    & ./profile.exe > raw.txt
    if ($LASTEXITCODE) {throw "Failed $Suite profile"}
    $lines=Get-Content raw.txt
    $records=@($lines -match '^window,')
    if ($records -notmatch '^window,\w+,\w+,\d+,\d+,[1-9]\d*,\d+,\d+$') {throw 'Invalid window record'}
    $rows=@($records | ConvertFrom-Csv -Header type,case,variant,index,reps,ns,allocs,bytes)
    if (@($lines -match '^sink,').Count -ne 1 -or $rows.Count+1 -ne $lines.Count) {throw 'Missing sink or unexpected output'}
    $rows | Export-Csv windows.csv -NoTypeInformation
    $fixtures=@(Get-ChildItem -Filter '*.f32' -File | Sort-Object Name)
    if ($Suite -eq 'matmul') {
        if (($fixtures.Name -join ',') -ne 'a.f32,at.f32,b.f32,bt.f32' -or ($fixtures | Where-Object Length -ne 2097152)) {
            throw 'Unexpected matrix fixture set'
        }
        $expected=@('nn','nt','tn','tt' | ForEach-Object { "$_/single"; "$_/parallel" }) + 'component/zero','component/gather'
    } elseif ($Suite -eq 'elementwise') {
        if (($fixtures.Name -join ',') -ne 'a_large.f32,a_small.f32,b_large.f32,b_small.f32' -or
            ($fixtures.Length -ne 4) -or (($fixtures | ForEach-Object Length) -join ',') -ne '33554432,1048576,33554432,1048576') {
            throw 'Unexpected elementwise fixture set'
        }
        $expected=@('reserve','first','repeat','zeros','compute','total' | ForEach-Object { "small/$_"; "large/$_" })
    } else {
        if (($fixtures.Name -join ',') -ne 'a.f32,b.f32,m.f32,n.f32' -or
            (($fixtures | ForEach-Object Length) -join ',') -ne '4194304,4194304,131072,4096') { throw 'Unexpected threshold fixtures' }
        $expected=foreach ($units in 32768,65536,131072,262144,524288,1048576) {
            foreach ($op in 'add','sub','mul','div','sum','mean','max','column','matmul') {
                "${op}_$units/single"; "${op}_$units/parallel"
            }
        }
    }
    $fixtures | ForEach-Object {
        [pscustomobject]@{file=$_.Name;bytes=$_.Length;sha256=(Get-FileHash $_.FullName).Hash}
    } | Export-Csv fixtures.csv -NoTypeInformation
    $groups=$rows | Group-Object { "$($_.case)/$($_.variant)" }
    if (Compare-Object ($expected | Sort-Object) ($groups.Name | Sort-Object)) {throw 'Unexpected profile cases'}
    foreach ($g in $groups) {
        $reps=if ($g.Name -like '*/single') {2} elseif ($g.Name -like '*/parallel') {5} else {10}
        if ($Suite -eq 'elementwise') { $reps=if ($g.Name -like 'small/*') {50} else {5} }
        if ($Suite -eq 'thresholds') { $reps=4194304/[int](($g.Name -split '[_/]')[1]) }
        if (($g.Group.index -join ',') -ne '0,1,2,3,4,5,6' -or ($g.Group | Where-Object { [int]$_.reps -ne $reps })) {
            throw "Invalid windows for $($g.Name)"
        }
        $ns=@($g.Group | Select-Object -Skip 2 | ForEach-Object { [long]$_.ns/[int]$_.reps } | Sort-Object)
        $rate=if ($Suite -eq 'matmul' -and $g.Name -notlike 'component/*') { " effective_GBps=$([math]::Round(5242880/$ns[2],3))" }
        Write-Host "$($g.Name) median_ns=$([math]::Round($ns[2]))$rate"
    }
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB=$old
}
