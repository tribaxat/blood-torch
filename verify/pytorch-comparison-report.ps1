#Requires -Version 7.4
# Turns a folder written by verify/pytorch-comparison.ps1 into the faster, equal or slower table of
# docs/pytorch-comparison.md ("Verdicts"). It reads windows.csv, unavailable.csv and environment.json
# and writes report.csv and report.md next to them. The rules are the protocol's, fixed before the
# first measurement:
#   time per call of a window = ns / reps; a case sample is every sample-phase window of every round
#   ratio   = median(BloodTorch) / median(PyTorch)       below 1 means BloodTorch takes less time
#   equal   = ratio from 0.95 to 1.05 inclusive AND the min-max ranges of the two samples overlap
#   faster  = not equal and ratio below 1; slower = not equal and ratio above 1
#   a verdict outside the equal band whose ranges overlap carries the note "ranges overlap"
param([Parameter(Mandatory)][string]$Run)
$ErrorActionPreference = 'Stop'
$dir = (Resolve-Path -LiteralPath $Run).Path
foreach ($f in 'windows.csv','environment.json') { if (!(Test-Path "$dir/$f")) { throw "$f is missing in $dir" } }
$meta = (Get-Content -Raw "$dir/environment.json" | ConvertFrom-Json).meta
$windows = @(Import-Csv "$dir/windows.csv" | Where-Object { $_.phase -eq 'sample' })
$unavailable = @(if (Test-Path "$dir/unavailable.csv") { Import-Csv "$dir/unavailable.csv" })
if (!$windows.Count) { throw 'No sample windows' }

function Get-Stat($rows) {
    $x = @($rows | ForEach-Object { [double]$_.ns_per_call } | Sort-Object)
    if (!$x.Count) { return $null }
    $mid = [int][math]::Floor($x.Count/2)
    $median = if ($x.Count % 2) { $x[$mid] } else { ($x[$mid-1]+$x[$mid])/2 }
    [pscustomobject]@{ median = $median; min = $x[0]; max = $x[-1]; n = $x.Count }
}
function Get-Verdict($b, $t) {
    $ratio = $b.median/$t.median
    $overlap = $b.min -le $t.max -and $t.min -le $b.max
    $equal = $ratio -ge 0.95 -and $ratio -le 1.05 -and $overlap
    $verdict = if ($equal) { 'equal' } elseif ($ratio -lt 1) { 'faster' } else { 'slower' }
    [pscustomobject]@{ ratio = $ratio; verdict = $verdict; note = if (!$equal -and $overlap) { 'ranges overlap' } else { '' } }
}

$rows = @()
$groups = $windows | Group-Object case,config
foreach ($g in $groups) {
    $case = $g.Group[0].case; $config = $g.Group[0].config
    $blood = @($g.Group | Where-Object side -eq 'bloodtorch' | ForEach-Object variant | Sort-Object -Unique)
    $torch = @($g.Group | Where-Object side -eq 'pytorch' | ForEach-Object variant | Sort-Object -Unique)
    $missing = @($unavailable | Where-Object { $_.case -eq $case -and $_.config -eq $config } | ForEach-Object variant | Sort-Object -Unique)
    $wanted = if ($case -like 'gpt_*') { 'eager','compiled' } elseif ($case -match '^cuda_.*_(forward|backward)$') { 'library','compiled' } else { 'library' }
    foreach ($bv in $blood) {
        foreach ($tv in $wanted) {
            $row = [ordered]@{ case = $case; threads = $config; bloodtorch = $bv; pytorch = $tv; bloodtorch_median_ns = ''; pytorch_median_ns = ''
                bloodtorch_min_ns = ''; bloodtorch_max_ns = ''; pytorch_min_ns = ''; pytorch_max_ns = ''; ratio = ''; windows = ''; verdict = ''; note = '' }
            if ($tv -notin $torch) {
                $reason = @($unavailable | Where-Object { $_.case -eq $case -and $_.config -eq $config -and $_.variant -eq $tv } | ForEach-Object reason | Select-Object -First 1)
                $row.verdict = 'unavailable'; $row.note = if ($reason) { $reason[0] } else { 'no windows' }
            } else {
                $b = Get-Stat ($g.Group | Where-Object { $_.side -eq 'bloodtorch' -and $_.variant -eq $bv })
                $t = Get-Stat ($g.Group | Where-Object { $_.side -eq 'pytorch' -and $_.variant -eq $tv })
                $v = Get-Verdict $b $t
                $row.bloodtorch_median_ns = [math]::Round($b.median,1); $row.pytorch_median_ns = [math]::Round($t.median,1)
                $row.bloodtorch_min_ns = [math]::Round($b.min,1); $row.bloodtorch_max_ns = [math]::Round($b.max,1)
                $row.pytorch_min_ns = [math]::Round($t.min,1); $row.pytorch_max_ns = [math]::Round($t.max,1)
                $row.ratio = [math]::Round($v.ratio,3); $row.windows = "$($b.n)/$($t.n)"; $row.verdict = $v.verdict; $row.note = $v.note
                if ($bv -eq 'into') { $row.note = (@($row.note,'result allocated outside the window') | Where-Object { $_ }) -join '; ' }
            }
            $rows += [pscustomobject]$row
        }
    }
}
$rows = $rows | Sort-Object @{ e = { if ($_.case -like 'cuda_*') { 1 } else { 0 } } }, @{ e = { $_.case -like 'gpt_*' } }, case, threads, bloodtorch, pytorch
$rows | Export-Csv "$dir/report.csv" -NoTypeInformation

function Format-Time([object]$ns) {
    if ($ns -eq '') { return '' }
    $x = [double]$ns
    if ($x -ge 1e6) { '{0:N2} ms' -f ($x/1e6) } elseif ($x -ge 1e3) { '{0:N1} us' -f ($x/1e3) } else { '{0:N0} ns' -f $x }
}
$md = [System.Collections.Generic.List[string]]::new()
if ($meta.smoke) { $md.Add('**SMOKE RUN: not for publication. The windows are one call each and prove only that the scripts work.**'); $md.Add('') }
# The protocol fixes 3 rounds and 2 warmup and 5 sample windows, and a clean checkout.
$off = @()
if (!$meta.smoke -and $meta.rounds -ne 3) { $off += "rounds $($meta.rounds) instead of 3" }
if (!$meta.smoke -and ($meta.warmup_windows -ne 2 -or $meta.sample_windows -ne 5)) { $off += "windows $($meta.warmup_windows) and $($meta.sample_windows) instead of 2 and 5" }
if ($meta.dirty) { $off += 'the checkout had uncommitted changes' }
if ($off) { $md.Add("**DEVIATES FROM THE PROTOCOL: $($off -join '; '). Not a protocol run.**"); $md.Add('') }
$md.Add("Protocol version $(if ($meta.protocol_version) { $meta.protocol_version } else { 1 })."); $md.Add('')
$md.Add("BloodTorch $($meta.bloodtorch_version) at revision ``$($meta.revision)`` (clean checkout: $(-not $meta.dirty)), Blood ``$($meta.blood)``, PyTorch ``$($meta.torch)`` with CUDA $($meta.torch_cuda), Python $($meta.python).")
$md.Add("$($meta.cpu), $($meta.physical_cores) cores and $($meta.logical_cores) logical, PyTorch default threads $($meta.torch_default_threads). GPU: $($meta.gpu). Rounds: $($meta.rounds), windows per round: $($meta.warmup_windows) warmup and $($meta.sample_windows) sample.")
$md.Add('')
$md.Add('Time per call, median of the sample windows of all rounds. Ratio is BloodTorch divided by PyTorch: below 1, BloodTorch takes less time. BloodTorch `parallel` (threads `all`) is the `_parallel` operator with one worker per physical core. BloodTorch `into` writes into a result allocated before the windows and times only the call, while PyTorch allocates inside the window, so `into` rows are not like for like (protocol version 2). Threads: `1` is one thread on both sides, `all` the default of each side (see the protocol), `device` the GPU.')
$md.Add('')
$md.Add('| Case | Threads | BloodTorch | PyTorch | BloodTorch median | PyTorch median | Ratio | Verdict | Note |')
$md.Add('| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |')
foreach ($r in $rows) {
    $md.Add("| $($r.case) | $($r.threads) | $($r.bloodtorch) | $($r.pytorch) | $(Format-Time $r.bloodtorch_median_ns) | $(Format-Time $r.pytorch_median_ns) | $($r.ratio) | $($r.verdict) | $($r.note) |")
}
$md.Add('')
$md.Add('| Threads | Faster | Equal | Slower | Unavailable |')
$md.Add('| --- | ---: | ---: | ---: | ---: |')
foreach ($c in $rows | Group-Object threads) {
    $n = @{}; foreach ($v in 'faster','equal','slower','unavailable') { $n[$v] = @($c.Group | Where-Object verdict -eq $v).Count }
    $md.Add("| $($c.Name) | $($n.faster) | $($n.equal) | $($n.slower) | $($n.unavailable) |")
}
$md | Set-Content "$dir/report.md"
$md | ForEach-Object { Write-Host $_ }
