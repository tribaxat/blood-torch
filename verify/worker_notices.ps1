#Requires -Version 7.4
# Compare docs/worker-notices.md with freshly built CPU and CUDA workers: the DLL names
# each file carries, the DLLs beside it, the listed notice files and the cuBLAS version.
# A record, not legal advice. It reads NVIDIA files in place and never copies them.
param(
    [switch]$CpuOnly,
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
function Test-Inventory([string[]]$Lines, [hashtable]$Named, [hashtable]$Beside, [string]$CublasVersion, [bool]$CheckCuda) {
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
        if (!(Test-Path -LiteralPath $full)) { $problems += "listed notice file $path does not exist" }
    }
    $terms = @(Get-Rows $Lines 'Licence terms')
    if (!$terms) { $problems += 'no licence terms listed' }
    foreach ($row in $terms) { if ($row.Line -notmatch '\*\*unverified\*\*') { $problems += "term $($row.Key) is not marked unverified" } }
    if ($CheckCuda -and ($Lines -join "`n") -notmatch [regex]::Escape($CublasVersion)) { $problems += "cuBLAS file version $CublasVersion is not recorded" }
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
    $named = @{}; $beside = @{}
    foreach ($worker in 'cpu', 'cuda') {
        if ($worker -eq 'cuda' -and !$checkCuda) { continue }
        $buildArgs = @('-NoProfile', '-File', "$root/runtime/build.ps1", '-OutputDirectory', $out.FullName)
        if ($worker -eq 'cuda') { $buildArgs += @('-Gpu', '-Cuda', $Cuda) }
        & pwsh @buildArgs | Out-Host
        $exe = Join-Path $out.FullName "bloodtorch-$worker.exe"
        if (!(Test-Path $exe)) { throw "No $worker worker was built" }
        $named[$worker] = Get-DllNames $exe
        $beside[$worker] = @(Get-ChildItem $out.FullName -Filter '*.dll' | ForEach-Object { $_.Name.ToLowerInvariant() })
        Write-Output "$worker bytes=$((Get-Item $exe).Length) sha256=$((Get-FileHash $exe).Hash)"
        Write-Output "$worker dlls=$($named[$worker] -join ',')"
    }
    $version = ''
    if ($checkCuda) {
        foreach ($dll in 'cublas64_13.dll', 'cublasLt64_13.dll') {
            $file = Get-ChildItem -LiteralPath $Cuda -Recurse -Filter $dll | Select-Object -First 1
            Write-Output "$dll file_version=$($file.VersionInfo.FileVersion) bytes=$($file.Length) sha256=$((Get-FileHash $file.FullName).Hash)"
            if ($dll -eq 'cublas64_13.dll') { $version = $file.VersionInfo.FileVersion }
        }
    }
    Write-Output "revision=$(git -C $root rev-parse HEAD) blood=$(& "$root/.tools/bin/blood.exe" --version)"

    # Valid control: the committed inventory must agree with this machine.
    $problems = @(Test-Inventory $lines $named $beside $version $checkCuda)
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
           Lines = @(Add-After $lines 'Licence terms' '| T0 | a term read | verified |') }
    )
    foreach ($case in $cases) {
        $found = @(Test-Inventory $case.Lines $named $beside $version $checkCuda)
        if (!($found | Where-Object { $_ -like "*$($case.Expect)*" })) { throw "Counterexample '$($case.Name)' was not refused with '$($case.Expect)'; got: $($found -join '; ')" }
        Write-Output "ok: refused $($case.Name)"
    }
    $extra = @{ cpu = @($beside.cpu + 'stray.dll'); cuda = $beside.cuda }
    if (!(Test-Inventory $lines $named $extra $version $checkCuda | Where-Object { $_ -like '*beside it*' })) { throw 'A DLL beside the worker was not refused' }
    Write-Output 'ok: refused a DLL beside the worker'
    if (!$checkCuda) { Write-Output 'not tested: the CUDA worker (-CpuOnly)' }
} finally { Remove-Item -Recurse -Force $out }
