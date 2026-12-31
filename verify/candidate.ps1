#Requires -Version 7.4
# Test only tracked contents in a fresh external directory. The checkout
# supplies the pinned compiler and linker, never the application sources.
param([switch]$Gpu)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=Split-Path -Parent $PSScriptRoot
$sha=git -C $root rev-parse HEAD
$test=New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) "candidate-$([guid]::NewGuid())")
$archive=Join-Path $test.FullName 'source.zip'
$source=(New-Item -ItemType Directory -Path "$test/source").FullName
$old=$env:Path,$env:BLOODTORCH_CUDA,$env:BLOOD_NO_VERDICT_CACHE
try {
    git -C $root archive --format=zip -o $archive $sha
    $entries=[IO.Compression.ZipFile]::OpenRead($archive)
    $utf8=[Text.UTF8Encoding]::new($false,$true)
    try {
        foreach ($entry in $entries.Entries) {
            if ($entry.FullName.EndsWith('/')) {continue}
            if ($entry.FullName -match '(^|/)(\.tools|runs|\.env|ROADMAP\.md)(/|$)' -or
                $entry.FullName -notmatch '(^LICENSE$|^\.gitattributes$|^\.gitignore$|\.(blood|ps1|md|svg|yml|json|jsonl|csv|txt|log|cpp|py)$)') {
                throw "Unexpected archive entry $($entry.FullName)"
            }
            # All permitted entries are text. Disable BOM auto-detection so UTF-16 also fails.
            $reader=[IO.StreamReader]::new($entry.Open(),$utf8,$false)
            try { [void]$reader.ReadToEnd() }
            catch [Text.DecoderFallbackException] { throw "Invalid UTF-8 in $($entry.FullName)" }
            finally { $reader.Dispose() }
        }
        Write-Output "revision=$sha entries=$($entries.Entries.Count) sha256=$((Get-FileHash $archive).Hash)"
    } finally { $entries.Dispose() }
    [IO.Compression.ZipFile]::ExtractToDirectory($archive,$source)
    if (!(Select-String -Path "$source/LICENSE" -SimpleMatch 'MIT License')) { throw 'Missing distribution license' }
    foreach ($path in 'package.blood','gpu/package.blood') {
        if (!(Select-String -Path "$source/$path" -SimpleMatch 'version: "0.6.2"')) { throw "Unexpected version $path" }
    }
    if (!(Select-String -Path "$source/runtime/worker.blood" -SimpleMatch 'WORKER_VERSION: str = "0.6.2"')) { throw 'Unexpected worker version' }
    foreach ($file in Get-ChildItem $source -Filter '*.md' -File -Recurse) {
        foreach ($match in [regex]::Matches([IO.File]::ReadAllText($file.FullName),'\]\(([^)#]+)(?:#[^)]*)?\)')) {
            $target=$match.Groups[1].Value
            if ($target -notmatch '^https?://' -and !(Test-Path -LiteralPath (Join-Path $file.DirectoryName $target))) {
                throw "Broken link in $($file.Name) to $target"
            }
        }
    }
    # Copy only the bootstrapped distribution, excluding all optional
    # comparators and locally installed accelerator toolkits.
    $tools=(New-Item -ItemType Directory "$source/.tools").FullName
    foreach ($component in 'bin','llvm','share') {
        Copy-Item -LiteralPath "$root/.tools/$component" -Destination $tools -Recurse
    }
    $env:Path="$env:WINDIR\System32;$env:WINDIR"
    $env:BLOOD_NO_VERDICT_CACHE='1'
    $env:BLOODTORCH_CUDA=$null
    Push-Location $source
    try {
        & ./build.ps1
        ./bloodtorch.exe train small 5 smoke.bt 42 | Out-Null
        $score=./bloodtorch.exe score smoke.bt
        if ($score -notmatch '^validation=([0-9.]+)$' -or [double]$Matches[1] -ge 5.0) { throw "Smoke failed $score" }
        Write-Output "Legacy smoke $score"
        ./bloodtorch.exe train-v3 1x32 5 custom.bt 42 | Out-Null
        ./bloodtorch.exe score custom.bt
        & ./runtime/build.ps1
        & ./verify/resume.ps1
        & ./verify/batches.ps1
        & ./verify/snapshots.ps1 | Out-Null
        if ($Gpu) {
            $env:BLOODTORCH_CUDA=if ($old[1]) { $old[1] } else { "$root/.tools/cu13" }
            & ./runtime/build.ps1 -Gpu
            & ./gpu/build.ps1
            & ./gpu/library.ps1 -Run
            & ./gpu/run.ps1 check-batch 8x320 4 128
            & ./verify/precision.ps1 -Gpu
        }
    } finally { Pop-Location }
    Write-Output 'Archive smoke passed'
} finally {
    $env:Path,$env:BLOODTORCH_CUDA,$env:BLOOD_NO_VERDICT_CACHE=$old
    if ($test.Parent.FullName -eq (Get-Item -LiteralPath ([IO.Path]::GetTempPath())).FullName.TrimEnd('\') -and
        $test.Name -match '^candidate-[a-f0-9-]{36}$') {
        Remove-Item -LiteralPath $test.FullName -Recurse -Force
    }
}
