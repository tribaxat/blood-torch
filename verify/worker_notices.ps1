#Requires -Version 7.4
# Compare docs/worker-notices.md with freshly built CPU and CUDA workers: the DLL names
# each file carries, the DLLs beside it, the listed notice files, and the sizes and SHA-256
# of the executables, cuBLAS DLLs and notice files, the Blood version and the cuBLAS version.
# A record, not legal advice. It reads NVIDIA files in place and never copies them.
param(
    [switch]$CpuOnly,
    [string]$Toolkit = (Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA\v13.5'),
    [string]$Cuda = $(if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { Join-Path (Split-Path -Parent $PSScriptRoot) '.tools\cu13' })
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$inventory = Join-Path $root 'docs/worker-notices.md'

function Get-Rows([string[]]$Lines, [string]$Heading) {
    $in = $false
    foreach ($line in $Lines) {
        if ($line -match '^## ') { $in = $line -eq "## $Heading"; continue }
        if ($in -and $line -match '^\| `?([^|`]+?)`? \|(.*)\|\s*$' -and $Matches[1] -notmatch '^(-+|Name|File|Term|DLL)$') {
            [pscustomobject]@{ Key = $Matches[1]; Cells = @($Matches[2].Split('|') | ForEach-Object { $_.Trim() }); Line = $line }
        }
    }
}

# Returns the problems of one inventory against the facts of this machine. Empty means it agrees.
function Test-Inventory([string[]]$Lines, [hashtable]$Named, [hashtable]$Beside, [string]$CublasVersion, [bool]$CheckCuda, [hashtable]$Files, [string]$BloodVersion, [string]$CublasLibrary, [hashtable]$ToolkitHashes = @{}) {
    $problems = @()
    $dlls = @(Get-Rows $Lines 'DLL names in the executables')
    foreach ($worker in 'cpu', 'cuda') {
        if ($worker -eq 'cuda' -and !$CheckCuda) { continue }
        $col = if ($worker -eq 'cpu') { 0 } else { 1 }
        $listed = @($dlls | Where-Object { $_.Cells[$col] -eq 'yes' } | ForEach-Object { $_.Key.ToLowerInvariant() })
        foreach ($name in $Named[$worker]) { if ($name -notin $listed) { $problems += "$worker names $name, missing from the inventory" } }
        foreach ($name in $listed) { if ($name -notin $Named[$worker]) { $problems += "inventory lists $name for $worker, not in the file" } }
        foreach ($name in $Beside[$worker]) { $problems += "$worker has $name beside it, which the inventory does not expect" }
    }
    foreach ($row in Get-Rows $Lines 'Notice files') {
        $path = $row.Key
        if ($path -like '.tools/cu13/*') {
            if (!$CheckCuda) { continue }
            $full = Join-Path $Cuda $path.Substring(12)
        } else { $full = Join-Path $root $path }
        if (!(Test-Path -LiteralPath $full)) { $problems += "listed notice file $path does not exist"; continue }
        if ($path -like '.tools/*' -and $row.Line -notmatch (Get-FileHash -LiteralPath $full).Hash) { $problems += "notice file $path hash differs from the inventory or is not recorded" }
    }
    # Executables and DLLs: the row of each file must carry its size and SHA-256.
    $build = @(Get-Rows $Lines 'Inspected build')
    foreach ($name in $Files.Keys) {
        $row = $build | Where-Object { $_.Key -eq $name } | Select-Object -First 1
        if (!$row) { $problems += "inspected build has no row for $name"; continue }
        if ($row.Line -notmatch $Files[$name].Hash) { $problems += "$name hash differs from the inventory" }
        if ($row.Line -notmatch [regex]::Escape(('{0:N0}' -f $Files[$name].Bytes))) { $problems += "$name size differs from the inventory" }
    }
    $bloodRow = $build | Where-Object { $_.Key -eq 'Blood' } | Select-Object -First 1
    if (!$bloodRow -or $bloodRow.Line -notmatch [regex]::Escape($BloodVersion)) { $problems += "Blood version $BloodVersion is not recorded" }
    $terms = @(Get-Rows $Lines 'Licence terms')
    if (!$terms) { $problems += 'no licence terms listed' }
    foreach ($row in $terms) { if ($row.Line -notmatch '\*\*unverified\*\*') { $problems += "term $($row.Key) is not marked unverified" } }
    $cudaRow = $build | Where-Object { $_.Key -eq 'CUDA' } | Select-Object -First 1
    if ($CheckCuda -and (!$cudaRow -or $cudaRow.Line -notmatch [regex]::Escape($CublasVersion))) { $problems += "cuBLAS file version $CublasVersion is not recorded" }
    # The library version the DLL reports about itself, and a toolkit row that says what is known.
    if ($CheckCuda -and (!$cudaRow -or $cudaRow.Line -notmatch ('Version ' + [regex]::Escape($CublasLibrary) + '(?!\d|\.\d)'))) { $problems += "cuBLAS library version $CublasLibrary is not recorded" }
    $toolkit = $build | Where-Object { $_.Key -eq 'CUDA Toolkit' } | Select-Object -First 1
    if ($CheckCuda -and (!$toolkit -or $toolkit.Line -notmatch '\*\*Unidentified\.\*\*')) { $problems += 'CUDA Toolkit row is missing or does not mark the toolkit unidentified' }
    # Toolkit 13.5 comparison: its recorded hashes must be the installed files', and the local DLLs must differ.
    if ($CheckCuda) {
        $cmp = @(Get-Rows $Lines 'Toolkit comparison')
        foreach ($dll in $ToolkitHashes.Keys) {
            $row = $cmp | Where-Object { $_.Key -eq $dll } | Select-Object -First 1
            if (!$row -or $row.Line -notmatch $ToolkitHashes[$dll]) { $problems += "toolkit 13.5 hash of $dll is not recorded or differs" }
            if ($ToolkitHashes[$dll] -eq $Files[$dll].Hash) { $problems += "$dll is the toolkit 13.5 file, so the inventory's not-from-13.5 statement is false" }
        }
    }
    $problems
}

# Names ending in .dll that occur anywhere in the file, as the loader or the Blood runtime would read them.
function Get-DllNames([string]$Path) {
    $text = [Text.Encoding]::Latin1.GetString([IO.File]::ReadAllBytes($Path))
    @([regex]::Matches($text, '[A-Za-z0-9_.-]+\.dll') | ForEach-Object { $_.Value.ToLowerInvariant() } | Sort-Object -Unique)
}

# Emit the inventory with extra lines placed right after a heading.
function Add-After([string[]]$Lines, [string]$Heading, [string[]]$Extra) {
    foreach ($line in $Lines) { $line; if ($line -eq "## $Heading") { ''; $Extra } }
}

$lines = [IO.File]::ReadAllLines($inventory)
$checkCuda = !$CpuOnly
if ($checkCuda -and !(Get-ChildItem -LiteralPath $Cuda -Recurse -Filter cublas64_13.dll -ErrorAction SilentlyContinue)) {
    throw "CUDA 13 root not found at $Cuda. Set BLOODTORCH_CUDA or pass -CpuOnly (the CUDA worker is then not checked)."
}
$out = New-Item -ItemType Directory -Path (Join-Path $root "runs/worker-notices-$([guid]::NewGuid().ToString('N').Substring(0,8))")
try {
    $named = @{}; $beside = @{}; $files = @{}
    foreach ($worker in 'cpu', 'cuda') {
        if ($worker -eq 'cuda' -and !$checkCuda) { continue }
        $buildArgs = @('-NoProfile', '-File', "$root/runtime/build.ps1", '-OutputDirectory', $out.FullName)
        if ($worker -eq 'cuda') { $buildArgs += @('-Gpu', '-Cuda', $Cuda) }
        & pwsh @buildArgs | Out-Host
        $exe = Join-Path $out.FullName "bloodtorch-$worker.exe"
        if (!(Test-Path $exe)) { throw "No $worker worker was built" }
        $named[$worker] = Get-DllNames $exe
        $beside[$worker] = @(Get-ChildItem $out.FullName -Filter '*.dll' | ForEach-Object { $_.Name.ToLowerInvariant() })
        $files["bloodtorch-$worker.exe"] = @{ Hash = (Get-FileHash $exe).Hash; Bytes = (Get-Item $exe).Length }
        Write-Output "$worker bytes=$((Get-Item $exe).Length) sha256=$((Get-FileHash $exe).Hash)"
        Write-Output "$worker dlls=$($named[$worker] -join ',')"
    }
    $version = ''; $library = ''
    if ($checkCuda) {
        foreach ($dll in 'cublas64_13.dll', 'cublasLt64_13.dll') {
            $file = Get-ChildItem -LiteralPath $Cuda -Recurse -Filter $dll | Select-Object -First 1
            $files[$dll] = @{ Hash = (Get-FileHash $file.FullName).Hash; Bytes = $file.Length }
            Write-Output "$dll file_version=$($file.VersionInfo.FileVersion) bytes=$($file.Length) sha256=$((Get-FileHash $file.FullName).Hash)"
            if ($dll -eq 'cublas64_13.dll') {
                $version = $file.VersionInfo.FileVersion
                $library = [regex]::Match($file.VersionInfo.FileDescription, 'Version (\d+(\.\d+)+)').Groups[1].Value
                if (!$library) { throw "cublas64_13.dll reports no library version in its description: $($file.VersionInfo.FileDescription)" }
            }
        }
    }
    $tkHashes = @{}
    if ($checkCuda) {
        foreach ($dll in 'cublas64_13.dll', 'cublasLt64_13.dll') {
            $f = Join-Path $Toolkit "bin\x64\$dll"
            if (Test-Path -LiteralPath $f) { $tkHashes[$dll] = (Get-FileHash -LiteralPath $f).Hash }
        }
        if ($tkHashes.Count -ne 2) { $tkHashes = @{}; Write-Output "not tested: the toolkit 13.5 hashes (no toolkit at $Toolkit)" }
    }
    $bloodOut = (& "$root/.tools/bin/blood.exe" --version | Out-String).Trim()
    $bloodVersion = [regex]::Match($bloodOut, '\d+\.\d+\.\d+').Value
    Write-Output "revision=$(git -C $root rev-parse HEAD) blood=$bloodOut"

    # Valid control: the committed inventory must agree with this machine.
    $problems = @(Test-Inventory $lines $named $beside $version $checkCuda $files $bloodVersion $library $tkHashes)
    if ($problems) { $problems | ForEach-Object { Write-Output "problem: $_" }; throw "Inventory disagrees with the built workers ($($problems.Count) problems)" }
    Write-Output 'ok: inventory agrees with the built workers'

    # Counterexamples: each single change must be refused for its own reason.
    $cases = @(
        @{ Name = 'a DLL row removed'; Expect = 'missing from the inventory'
           Lines = @($lines | Where-Object { $_ -notmatch '^\| `kernel32\.dll`' }) },
        @{ Name = 'a DLL the file lacks'; Expect = 'not in the file'
           Lines = @(Add-After $lines 'DLL names in the executables' '| `phantom.dll` | yes | yes | test |') },
        @{ Name = 'a missing notice file'; Expect = 'does not exist'
           Lines = @(Add-After $lines 'Notice files' '| `.tools/NO-SUCH-NOTICE.md` | always | test |') },
        @{ Name = 'a term without the unverified mark'; Expect = 'not marked unverified'
           Lines = @(Add-After $lines 'Licence terms' '| T0 | a term read | verified |') },
        @{ Name = 'a changed executable hash'; Expect = 'bloodtorch-cpu.exe hash differs'
           Lines = @($lines | ForEach-Object { if ($_ -match '^\| `bloodtorch-cpu\.exe` \|') { $_ -replace '[0-9A-F]{64}', ('0' * 64) } else { $_ } }) },
        @{ Name = 'a changed executable size'; Expect = 'bloodtorch-cpu.exe size differs'
           Lines = @($lines | ForEach-Object { if ($_ -match '^\| `bloodtorch-cpu\.exe` \|') { $_ -replace '[\d,]+ bytes', '1 bytes' } else { $_ } }) },
        @{ Name = 'a changed notice file hash'; Expect = 'notice file .tools/LICENSE hash differs'
           Lines = @($lines | ForEach-Object { if ($_ -match '^\| `\.tools/LICENSE` \|') { $_ -replace '[0-9A-F]{64}', ('0' * 64) } else { $_ } }) },
        @{ Name = 'another Blood version'; Expect = 'Blood version'; Blood = '9.9.9'; Lines = $lines }
    )
    if ($checkCuda) {
        $cases += @{ Name = 'a changed cuBLAS hash'; Expect = 'cublas64_13.dll hash differs'
                     Lines = @($lines | ForEach-Object { if ($_ -match '^\| `cublas64_13\.dll` \|') { $_ -replace '[0-9A-F]{64}', ('0' * 64) } else { $_ } }) }
        $cases += @{ Name = 'a changed cuBLAS version'; Expect = 'cuBLAS file version'; Version = '1,2,3,4'; Lines = $lines }
        $cases += @{ Name = 'another cuBLAS library version'; Expect = 'cuBLAS library version'; Library = '9.9.9'; Lines = $lines }
        $cases += @{ Name = 'a CUDA Toolkit row removed'; Expect = 'CUDA Toolkit row is missing'
                     Lines = @($lines | Where-Object { $_ -notmatch '^\| CUDA Toolkit \|' }) }
        $cases += @{ Name = 'a CUDA Toolkit row that claims nothing'; Expect = 'CUDA Toolkit row is missing'
                     Lines = @($lines | ForEach-Object { if ($_ -match '^\| CUDA Toolkit \|') { '| CUDA Toolkit | unknown |' } else { $_ } }) }
        $cases += @{ Name = 'a CUDA Toolkit row that claims an identified toolkit'; Expect = 'CUDA Toolkit row is missing'
                     Lines = @($lines | ForEach-Object { if ($_ -match '^\| CUDA Toolkit \|') { '| CUDA Toolkit | 13.9 (`nvcc` release 13.9), toolkit release 13.9. |' } else { $_ } }) }
        $cases += @{ Name = 'a longer cuBLAS library version that starts with the real one'; Expect = 'cuBLAS library version'
                     Lines = @($lines | ForEach-Object { if ($_ -match '^\| CUDA \|') { $_ -replace "Version $([regex]::Escape($library))", "Version $($library)0" } else { $_ } }) }
        if ($tkHashes.Count) {
            $cases += @{ Name = 'a changed toolkit 13.5 hash'; Expect = 'toolkit 13.5 hash of cublas64_13.dll'
                         Lines = @($lines | ForEach-Object { if ($_ -match '^\| `cublas64_13\.dll` \|.*Version 13\.11') { $_ -replace '[0-9A-F]{64}', ('0' * 64) } else { $_ } }) }
        }
        $cases += @{ Name = 'cuBLAS missing from the CUDA worker'; Expect = 'not in the file'; Lines = $lines
                     Named = @{ cpu = $named.cpu; cuda = @($named.cuda | Where-Object { $_ -ne 'cublas64_13.dll' }) } }
    }
    foreach ($case in $cases) {
        $found = @(Test-Inventory $case.Lines $(if ($case.Named) { $case.Named } else { $named }) $beside $(if ($case.Version) { $case.Version } else { $version }) $checkCuda $files $(if ($case.Blood) { $case.Blood } else { $bloodVersion }) $(if ($case.Library) { $case.Library } else { $library }) $tkHashes)
        if (!($found | Where-Object { $_ -like "*$($case.Expect)*" })) { throw "Counterexample '$($case.Name)' was not refused with '$($case.Expect)'; got: $($found -join '; ')" }
        Write-Output "ok: refused $($case.Name)"
    }
    $extra = @{ cpu = @($beside.cpu + 'stray.dll'); cuda = $beside.cuda }
    if (!(Test-Inventory $lines $named $extra $version $checkCuda $files $bloodVersion | Where-Object { $_ -like '*beside it*' })) { throw 'A DLL beside the worker was not refused' }
    Write-Output 'ok: refused a DLL beside the worker'
    if (!$checkCuda) { Write-Output 'not tested: the CUDA worker (-CpuOnly)' }
} finally { Remove-Item -Recurse -Force $out }

exit 0
