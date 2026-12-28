#Requires -Version 7.4
# Run both examples (classifier, GPT) from independent projects.
#   -Revision <sha>  the projects depend on github:tribaxat/blood-torch at that pushed commit
#   -Local           the projects depend on a copy of this checkout by path (no network)
# Each project is a new folder in runs/. The program text of an example always comes from this
# checkout. Checks, in -Revision mode: the lock names exactly the commit; the dependency grant is
# exactly Scheduler in package.blood and the lock; a project without the grant is refused.
# In both modes: the program builds and runs with a restricted path (Blood tools and System32), no CUDA
# variable and no CUDA library reachable or imported, and no Python; the outputs meet their checks.
param([string]$Revision, [switch]$Local)
$ErrorActionPreference = 'Stop'
if ([bool]$Revision -eq [bool]$Local) { throw 'Supply exactly one of -Revision <sha> and -Local' }
if ($Revision -and $Revision -notmatch '^[a-f0-9]{40}$') { throw 'Supply a full commit SHA' }
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$mode = if ($Local) { 'local' } else { "revision $Revision" }
$report = [Collections.Generic.List[string]]::new()
function Pass($m) { $report.Add("ran      $m"); Write-Output "ok: $m" }
function Skip($m) { $report.Add("skipped  $m"); Write-Output "skipped: $m" }
function Need($ok, $m) { if (!$ok) { throw $m } }
function Native([scriptblock]$cmd, $what) {
    $out = (& $cmd 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE): $out" }
    $out
}

$old = $env:Path,$env:BLOOD_CC,$env:LIB
$cuda = Get-ChildItem Env: | Where-Object { $_.Name -match '^(CUDA|CUDNN|NVCUDA)' }
$base = New-Item -ItemType Directory -Path "$root/runs/examples-$([guid]::NewGuid().ToString('n'))"
Write-Output "mode: $mode; projects in $base"
$tools = "$root/.tools/bin;$root/.tools/llvm/bin"
$restricted = "$tools;$env:WINDIR/System32"

# No CUDA library on the restricted path, and no Python. nvcuda.dll is the driver and sits in System32
# on a machine with a GPU, so it is printed once and not required to be absent; the programs must not import it.
function Assert-NoCuda {
    foreach ($dir in $restricted -split ';') {
        $hit = Get-ChildItem -Path $dir -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^(cublas|cublasLt|cudart|cudnn|curand|cusolver|cusparse|cufft|nvrtc)\w*\.dll$' }
        Need (!$hit) "A CUDA library is reachable: $($hit.FullName -join ', ')"
    }
    if (Test-Path "$env:WINDIR/System32/nvcuda.dll") { Write-Output 'note: the GPU driver nvcuda.dll is in System32; the programs must not import it (checked below)' }
    if (Get-Command python,python3,py -ErrorAction SilentlyContinue) { throw 'Python is on the restricted path' }
}
function Assert-NoCudaImport($exe) {
    $text = [Text.Encoding]::Latin1.GetString([IO.File]::ReadAllBytes($exe))
    Need ($text -notmatch '(?i)(cublas|cudart|nvcuda|nvrtc|cudnn)') "$exe mentions a CUDA library"
}

try {
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    $env:Path = "$tools;$env:Path"
    foreach ($ex in @(@('classifier','classifier_demo'),@('gpt','gpt_demo'))) {
        $name,$ns = $ex
        $dir = New-Item -ItemType Directory -Path "$base/$name"
        Push-Location $dir
        try {
            Write-Output "== $name"
            if ($Local) {
                New-Item -ItemType Directory -Path lib,app | Out-Null
                Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination lib
                'Workspace { members: ["lib","app"] }' | Set-Content workspace.blood -Encoding ascii
                Copy-Item "$root/examples/$name/main.blood" app
                (Get-Content "$root/examples/$name/package.blood" -Raw).Replace('"../.."','"../lib"') | Set-Content app/package.blood -Encoding ascii
                # The workspace below replaces the committed package.blood, so check that file itself: right entry, path that resolves.
                $pkg = Get-Content "$root/examples/$name/package.blood" -Raw
                Need ($pkg -match 'source: \.Path \{ path: "(\.\./\.\.)" \}' -and (Test-Path (Join-Path "$root/examples/$name" "$($Matches[1])/package.blood"))) "examples/$name/package.blood does not depend on the library by a path that resolves to it"
                Need ($pkg -match "entry: `"$ns\.main`"") "examples/$name/package.blood has the wrong entry"
                Pass "$name committed package.blood: entry $ns.main, path dependency that resolves to the library"
                Set-Location app
                Skip "$name lock names the commit (a path dependency has no lock)"
                Skip "$name grant is exactly Scheduler, and is refused without it (a path dependency is not checked for grants)"
            } else {
                Copy-Item "$root/examples/$name/main.blood" .
                "Package { name: `"demo`", entry: `"$ns.main`" }" | Set-Content package.blood -Encoding ascii
                $null = Native { blood pkg add github:tribaxat/blood-torch --rev $Revision --name bloodtorch --caps Scheduler } 'pkg add'
                $lock = Get-Content package.lock -Raw
                Need ([regex]::Matches($lock,'commit: "([^"]+)"').Count -eq 1 -and $lock -match ('commit: "' + $Revision + '"')) 'The lock does not name exactly the revision'
                Need ([regex]::Matches($lock,'name: "').Count -eq 1) 'The lock has more than the one dependency'
                Need ($lock -match 'caps: \[\.Scheduler\]') 'The lock does not grant exactly Scheduler'
                Need ((Get-Content package.blood -Raw) -match 'caps: \[\.Scheduler\] \}\]') 'package.blood does not grant exactly Scheduler'
                $null = Native { blood check } 'check with the grant'
                Pass "$name lock names $Revision and the grant is exactly Scheduler in package.blood and the lock"
                # The negative: the same project without a grant must be refused.
                $none = New-Item -ItemType Directory -Path "$base/$name-nogrant"
                Push-Location $none
                try {
                    Copy-Item "$root/examples/$name/main.blood" .
                    "Package { name: `"demo`", entry: `"$ns.main`" }" | Set-Content package.blood -Encoding ascii
                    $null = Native { blood pkg add github:tribaxat/blood-torch --rev $Revision --name bloodtorch } 'pkg add without a grant'
                    $refused = (blood check 2>&1 | Out-String)
                    Need ($LASTEXITCODE -ne 0 -and $refused -match 'definition\(s\) refused') "A project without the grant was not refused: $refused"
                } finally { Pop-Location }
                Pass "$name without the grant is refused by blood check"
            }
            # Build and run with the restricted path.
            $env:Path = $restricted
            foreach ($v in $cuda) { Remove-Item "Env:$($v.Name)" -ErrorAction SilentlyContinue }
            Assert-NoCuda
            $clock = [Diagnostics.Stopwatch]::StartNew()
            $null = Native { blood build "$ns.main" --release -o "$name.exe" } 'build'
            Need (!(Get-ChildItem . -Filter *.dll)) 'A DLL sits beside the program'
            Assert-NoCudaImport "$PWD/$name.exe"
            Pass "$name builds, and runs below, with a Blood-and-System32 path, no CUDA variable or library and no Python ($([int]$clock.Elapsed.TotalSeconds) s to build)"
            if ($name -eq 'classifier') {
                $table = (./classifier.exe table 2>&1 | Out-String).Trim()
                $code = $LASTEXITCODE
                Write-Output $table
                Need ([regex]::Matches($table,'(?m)^seed \d+ (linear|mlp) ').Count -eq 10) 'Expected 10 trained rows'
                Need (!$code) "Protocol not met (exit $code)"
                Need ($table -match 'seeds failed 0 of 5, data not valid for 0 seeds' -and [regex]::Matches($table,'(?m)^seed \d+ success\r?$').Count -eq 5) 'Not all five seeds succeed'
                $one = Native { ./classifier.exe save 101 32 model.bin logits.bin } 'save'
                $m = [regex]::Match($one,'^saved seed 101 test_correct \d+/600 logits 7200 bytes digest (\d+)$')
                Need $m.Success "Unexpected save output: $one"
                $two = Native { ./classifier.exe load model.bin logits.bin } 'load'
                Need ($two -eq "loaded 7200 bytes equal digest $($m.Groups[1].Value)") "Reloaded logits differ: $one versus $two"
                Pass 'classifier: all five seeds succeed, and a second process reproduces the logits bit for bit'
            } else {
                $one = Native { ./gpt.exe save model.bin logits.bin } 'save'
                Write-Output $one
                $m = [regex]::Match($one,'^saved loss ([0-9.]+) -> ([0-9.]+) logits 65792 bytes digest (\d+)$')
                Need $m.Success "Unexpected save output: $one"
                Need ([double]$m.Groups[2].Value -lt [double]$m.Groups[1].Value) 'The loss did not fall'
                $two = Native { ./gpt.exe load model.bin logits.bin } 'load'
                Write-Output $two
                Need ($two -eq "loaded 65792 bytes equal digest $($m.Groups[3].Value)") "Reloaded logits differ: $one versus $two"
                $bad = (./gpt.exe 2>&1 | Out-String)
                Need ($LASTEXITCODE -ne 0 -and $bad -match 'blood failure: gpt_demo.Outcome' -and $bad -notmatch 'trap') "Bad arguments not refused cleanly: $bad"
                Pass 'gpt: the loss falls, and a second process reproduces the logits bit for bit'
            }
        } finally {
            Pop-Location
            $env:Path = "$tools;$($old[0])"
            foreach ($v in $cuda) { Set-Item "Env:$($v.Name)" $v.Value }
        }
    }
    Write-Output "`nSummary for $mode"
    $report | ForEach-Object { Write-Output "  $_" }
    Write-Output "examples verified ($mode)"
} finally {
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
    foreach ($v in $cuda) { Set-Item "Env:$($v.Name)" $v.Value }
}
exit 0
