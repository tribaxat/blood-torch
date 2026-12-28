#Requires -Version 7.4
# Recheck files written by a released tag (default v0.4.0) with the current CPU CLI and worker.
# Builds the tag in a scratch worktree below runs/ with its own scripts, writes one file per
# format, then loads, scores, samples and resumes one update with both builds. CPU results
# must match byte for byte. The scratch worktree is removed at the end. Not part of CI: it builds
# an old tag. Run after build.ps1 and runtime/build.ps1. Generated text only.
param([string]$Tag = 'v0.4.0', [switch]$Keep)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
foreach ($exe in "$root/bloodtorch.exe", "$root/runs/bloodtorch-cpu.exe") {
    if (!(Test-Path -LiteralPath $exe)) { throw "Build the current CLI and CPU worker first ($exe)" }
}
# A stale build would compare the tag with itself. Both executables must be newer than every tracked source they use.
$newest = git -C $root ls-files -- "*.blood" ":!:gpu" ":!:examples" ":!:benchmarks" ":!:verify" | ForEach-Object { (Get-Item -LiteralPath "$root/$_").LastWriteTimeUtc } | Sort-Object -Descending | Select-Object -First 1
foreach ($exe in "$root/bloodtorch.exe", "$root/runs/bloodtorch-cpu.exe") {
    if ((Get-Item -LiteralPath $exe).LastWriteTimeUtc -lt $newest) { throw "$exe is older than the sources. Run build.ps1 and runtime/build.ps1 first" }
}
# Keep bytes 1:1 in captured console text so non-UTF-8 samples stay distinct.
[Console]::OutputEncoding = [Text.Encoding]::Latin1
$id = [guid]::NewGuid().ToString('N')
$scratch = "$root/runs/v040-tag-$id"
$dir = (New-Item -ItemType Directory "$root/runs/v040-checkpoints-$id").FullName
$old = @{ cli = "$dir/old-bloodtorch.exe"; worker = "$dir/old-worker.exe" }
$new = @{ cli = "$root/bloodtorch.exe"; worker = "$root/runs/bloodtorch-cpu.exe" }
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$docs = @('A little tree. ' * 64)
$score = @{ op = 'score'; docs = @('The little tree.') }
$gen = @{ op = 'generate'; prompt = 'The'; length = 40 }

function Invoke-Session([string]$Worker, [object[]]$Requests) {
    $lines = $Requests | ForEach-Object { ConvertTo-Json -Compress -InputObject $_ }
    $output = (@($lines) + 'quit') | & $Worker 2> "$dir/stderr.log"
    if ($LASTEXITCODE -or @($output).Count -ne $Requests.Count) {
        throw "Session failed ($LASTEXITCODE) $(Get-Content "$dir/stderr.log")"
    }
    @($output | ConvertFrom-Json)
}
function Invoke-Cli([string]$Cli, [string[]]$Arguments) {
    $out = & $Cli @Arguments
    if ($LASTEXITCODE) { throw "CLI failed: $Arguments" }
    ($out -join "`n")
}
function Get-Magic([string]$Path) {
    $b = [IO.File]::OpenRead($Path)
    try { $buf = [byte[]]::new(4); $null = $b.Read($buf, 0, 4); [Text.Encoding]::ASCII.GetString($buf) } finally { $b.Dispose() }
}
function Get-Sha([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash }

try {
    git -C $root worktree add --detach $scratch $Tag | Out-Null
    if ($LASTEXITCODE) { throw "Cannot check out $Tag" }
    $tagCommit = (git -C $scratch rev-parse HEAD).Trim()
    # Share the pinned toolchain through a junction. Delete the link only, never the target.
    New-Item -ItemType Junction -Path "$scratch/.tools" -Target "$root/.tools" | Out-Null
    $pwsh = (Get-Process -Id $PID).Path
    & $pwsh -NoProfile -File "$scratch/build.ps1" -OutputFile $old.cli | Out-Host
    if ($LASTEXITCODE) { throw "$Tag build failed" }
    & $pwsh -NoProfile -File "$scratch/runtime/build.ps1" -OutputDirectory $dir | Out-Host
    if ($LASTEXITCODE) { throw "$Tag worker build failed" }
    Move-Item "$dir/bloodtorch-cpu.exe" $old.worker

    $results = [System.Collections.Generic.List[object]]::new()
    $failures = [System.Collections.Generic.List[string]]::new()
    function Assert-Same($Case, $Check, $A, $B) {
        $ja = $A | ConvertTo-Json -Compress -Depth 8; $jb = $B | ConvertTo-Json -Compress -Depth 8
        $same = $ja -ceq $jb
        $results.Add([pscustomobject]@{ case = $Case; check = $Check; match = $same; old = $ja; current = $jb })
        if (!$same) { $failures.Add("$Case $Check") }
    }

    # Worker cases: BT01, BT02, BTR1 and BTR2 use legacy bytes. BT03 and BTR3 are versioned.
    $legacyOpen = { param($memory, $merges) @{ docs = $docs; seed = 42; memory = $memory; merges = $merges } }
    $verOpen = @{ docs = $docs; seed = 42; size = '1x32'; memory = $true; merges = 8; context = 256; workers = 4 }
    $cases = @(
        @{ name = 'BT01';  open = (& $legacyOpen $false 0); ema = 0.0; resume = $false; versioned = $false; own = @{} }
        @{ name = 'BT02';  open = (& $legacyOpen $true 8);  ema = 0.0; resume = $false; versioned = $false; own = @{} }
        @{ name = 'BTR1';  open = (& $legacyOpen $true 8);  ema = 0.0; resume = $true;  versioned = $false; own = @{} }
        @{ name = 'BTR2';  open = (& $legacyOpen $true 8);  ema = 0.9; resume = $true;  versioned = $false; own = @{} }
        @{ name = 'BT03';  open = $verOpen; ema = 0.8; resume = $false; versioned = $true; own = @{ context = 256; workers = 4 } }
        @{ name = 'BTR3';  open = $verOpen; ema = 0.8; resume = $true;  versioned = $true; own = @{ context = 256; workers = 4 } }
        @{ name = 'BTR3 rows 4'; open = ($verOpen + @{ rows = 4 }); ema = 0.8; resume = $true; versioned = $true; own = @{ context = 256; workers = 4; rows = 4 } }
    )
    foreach ($c in $cases) {
        $name = $c.name
        $slug = $name -replace ' ', '-'
        $step = @{ op = 'step'; rate = 0.002; ema = $c.ema }
        $files = @{}
        foreach ($who in 'old', 'new') {
            $tool = if ($who -eq 'old') { $old } else { $new }
            $save = @{ op = 'save'; path = "$dir/$slug-$who.bin"; resume = $c.resume }
            if ($c.versioned) { $save.versioned = $true }
            $null = Invoke-Session $tool.worker @($c.open, $step, $save)
            $files[$who] = $save.path
        }
        # Same session on both builds gives the same bytes. The magic names the format.
        $magic = Get-Magic $files.old
        if ($magic -ne $slug.Substring(0, 4)) { throw "$name wrote $magic" }
        Assert-Same $name 'file bytes (sha256)' (Get-Sha $files.old) (Get-Sha $files.new)
        # Inference from the tag's file: load, score, sample. Resume files load with the average.
        $infer = @{ docs = @(); base = $files.old }
        $a = Invoke-Session $old.worker @($infer, $score, $gen)
        $b = Invoke-Session $new.worker @($infer, $score, $gen)
        if (![double]::IsFinite($b[1].bits) -or $b[1].bits -le 0) { throw "$name bad score" }
        Assert-Same $name "load, score ($($b[1].bits) bits/byte), generate" $a $b
        if ($c.resume) {
            # Resume one update. The caller supplies the same input, geometry and next rate.
            $again = @{ docs = $docs; base = $files.old; resume = $true } + $c.own
            $out = @{}
            foreach ($who in 'old', 'new') {
                $tool = if ($who -eq 'old') { $old } else { $new }
                $save = @{ op = 'save'; path = "$dir/$slug-$who-next.bin"; resume = $true }
                if ($c.versioned) { $save.versioned = $true }
                $r = Invoke-Session $tool.worker @($again, $step, $save)
                if ($r[0].step -ne 1 -or $r[1].step -ne 2 -or ![double]::IsFinite($r[1].loss) -or $r[1].loss -le 0) { throw "$name resume failed" }
                $out[$who] = @{ loss = $r[1].loss; sha = Get-Sha $save.path }
            }
            Assert-Same $name "resume step 2 loss ($($out.new.loss))" $out.old.loss $out.new.loss
            Assert-Same $name 'resume step 2 file (sha256)' $out.old.sha $out.new.sha
        }
    }

    # CLI files: BT01 from train, BT03 from train-v3. Load with both CLIs.
    foreach ($cli in @(@{ n = 'CLI BT01'; a = @('train', 'small', '5') }, @{ n = 'CLI BT03'; a = @('train-v3', '1x32', '5') })) {
        $slug = $cli.n -replace ' ', '-'
        $paths = @{}
        foreach ($who in 'old', 'new') {
            $tool = if ($who -eq 'old') { $old } else { $new }
            $paths[$who] = "$dir/$slug-$who.bt"
            $null = Invoke-Cli $tool.cli ($cli.a + @($paths[$who], '42'))
        }
        $want = if ($cli.n -eq 'CLI BT01') { 'BT01' } else { 'BT03' }
        if ((Get-Magic $paths.old) -ne $want) { throw "$($cli.n) wrote $(Get-Magic $paths.old)" }
        Assert-Same $cli.n 'file bytes (sha256)' (Get-Sha $paths.old) (Get-Sha $paths.new)
        $s = Invoke-Cli $new.cli @('score', $paths.old)
        Assert-Same $cli.n "score ($s)" (Invoke-Cli $old.cli @('score', $paths.old)) $s
        Assert-Same $cli.n 'eval (loss and sample)' (Invoke-Cli $old.cli @('eval', $paths.old)) (Invoke-Cli $new.cli @('eval', $paths.old))
        $r = Invoke-Session $new.worker @(@{ docs = @(); base = $paths.old }, $score)
        Assert-Same $cli.n 'worker loads CLI file (score)' (Invoke-Session $old.worker @(@{ docs = @(); base = $paths.old }, $score))[1].bits $r[1].bits
    }

    $results | Format-Table case, check, match -AutoSize | Out-Host
    $revision = (git -C $root rev-parse HEAD).Trim()
    $clean = !(git -C $root status --porcelain --untracked-files=no)
    [ordered]@{ tag = $Tag; tag_commit = $tagCommit; revision = $revision; clean_checkout = $clean; checks = $results } |
        ConvertTo-Json -Depth 6 | Set-Content "$dir/results.json" -Encoding utf8
    $summary = "tag=$Tag commit=$tagCommit current=$revision clean=$clean checks=$($results.Count) mismatches=$($failures.Count)"
    $summary | Set-Content "$dir/summary.txt" -Encoding ascii
    Write-Output $summary
    if ($failures.Count) { throw "Mismatch: $($failures -join '; ')" }
    Write-Output "$Tag checkpoint recheck passed"
} finally {
    if (!$Keep -and (Test-Path -LiteralPath $scratch)) {
        # Remove the junction itself first so the shared toolchain is never touched.
        if (Test-Path -LiteralPath "$scratch/.tools") { [IO.Directory]::Delete("$scratch/.tools") }
        git -C $root worktree remove --force $scratch
        git -C $root worktree prune
    }
}
