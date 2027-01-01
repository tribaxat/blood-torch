#Requires -Version 7.4
# Step time of the CUDA worker at 24x512, 2 rows, context 512 (1,024 targets), with and without recompute (issue #131).
# Protocol: benchmarks/recompute-cost-131/README.md. Opt-in, not CI: needs the RTX 3090 and the CUDA worker.
# Run runtime/build.ps1 -Gpu first, with no other trainer or build running. The load guard decides; it is not bypassed.
param([switch]$Smoke)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
. "$PSScriptRoot/pytorch-comparison-plan.ps1"
$worker = "$root/runs/bloodtorch-cuda.exe"
$cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
$warmups = if ($Smoke) { 1 } else { 5 }
$windows = if ($Smoke) { 1 } else { 3 }
$perWindow = if ($Smoke) { 2 } else { 20 }
$rounds = if ($Smoke) { 1 } else { 3 }
$dir = (New-Item -ItemType Directory -Path "$root/runs/recompute-timing-$(if ($Smoke) { 'smoke-' })$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"

$names = 'bloodtorch-cpu','bloodtorch-cuda','bloodtorch-gpu','bloodtorch','check','torch_gpu'
function Get-Load([string]$Kind) {
    1..4 | ForEach-Object {
        Start-Sleep -Milliseconds 250
        $v = if ($Kind -eq 'cpu') { try { (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average } catch { $null } }
             else { & nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits }
        if ($null -eq $v) { 'missing' } else { "$v".Trim() }
    }
}
$retries = 0
function Wait-Quiet([string]$Kind, [int]$Limit) {
    $deadline = [datetime]::UtcNow.AddSeconds(30)
    $load = Get-Load $Kind
    while (!(Test-ComparisonLoad $load $Limit) -and [datetime]::UtcNow -lt $deadline) {
        Write-Host "Retrying load guard ($Kind, readings $($load -join ','))"
        $script:retries++
        Start-Sleep -Seconds 2
        $load = Get-Load $Kind
    }
    if (!(Test-ComparisonLoad $load $Limit)) { throw "$Kind idle check failed ($($load -join ',')) for 30 s. Run this benchmark alone." }
}
function Assert-Idle {
    $p = Get-Process -Name $names -ErrorAction SilentlyContinue
    if ($p) { throw "Competing process: $(($p | ForEach-Object { $_.Name }) -join ',')" }
    Wait-Quiet 'cpu' 25
    Wait-Quiet 'gpu' 40
}
function Get-Clocks { (& nvidia-smi -i 0 --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used --format=csv,noheader).Trim() }

$meta = [ordered]@{
    revision = git -C $root rev-parse HEAD
    tree_clean = -not [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
    blood = (& "$root/.tools/bin/blood.exe" --version)
    cpu = (Get-CimInstance Win32_Processor).Name.Trim()
    gpu = (& nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv,noheader)
    worker_sha256 = (Get-FileHash $worker).Hash
    size = '24x512'; rows = 2; context = 512; targets = 1024; seed = 42; dtype = 'fp32'; rate = 0.002
    warmups = $warmups; windows = $windows; steps_per_window = $perWindow; rounds = $rounds; smoke = [bool]$Smoke
}
$docs = @('A blue kite over the hill. Mia picks it up. ' * 400)
$order = foreach ($r in 1..$rounds) { if ($r % 2) { $false, $true } else { $true, $false } }
$rows = @(); $n = 0
$old = $env:Path
try {
    $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
    foreach ($recompute in $order) {
        $n++
        Assert-Idle
        $before = Get-Clocks
        $open = @{size='24x512'; seed=42; docs=$docs; rows=2; context=512; workers=1; recompute=$recompute}
        $step = @{op='step'; rate=0.002; profile=$true}
        $lines = @($open, @{op='plan'})
        $lines += 1..($warmups + $windows * $perWindow) | ForEach-Object { $step }
        $raw = "$dir/process-$n-recompute-$recompute"
        # Steps are sent one at a time so each reply is timed on its own.
        $psi = [Diagnostics.ProcessStartInfo]::new($worker)
        $psi.RedirectStandardInput = $true; $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
        $psi.UseShellExecute = $false
        $proc = [Diagnostics.Process]::Start($psi)
        $err = $proc.StandardError.ReadToEndAsync()
        $replies = @(); $wall = @()
        foreach ($line in $lines) {
            $t = [Diagnostics.Stopwatch]::StartNew()
            $proc.StandardInput.WriteLine((ConvertTo-Json -Compress -InputObject $line)); $proc.StandardInput.Flush()
            $reply = $proc.StandardOutput.ReadLine()
            $t.Stop()
            if ($null -eq $reply) { break }
            $replies += $reply; $wall += $t.Elapsed.TotalMilliseconds
        }
        $after = Get-Clocks
        $proc.StandardInput.WriteLine('quit'); $proc.StandardInput.Close(); $proc.WaitForExit()
        $replies | Set-Content "$raw.jsonl"; $err.Result | Set-Content "$raw.stderr.txt"
        $complete = $replies.Count -eq $lines.Count -and $proc.ExitCode -eq 0
        Write-Host "process $n recompute=$recompute replies=$($replies.Count)/$($lines.Count) exit=$($proc.ExitCode)"
        if (!$complete) { $rows += [pscustomobject]@{process=$n;recompute=$recompute;window=0;status='failed';replies=$replies.Count;exit=$proc.ExitCode}; continue }
        $plan = $replies[1] | ConvertFrom-Json
        for ($w = 0; $w -lt $windows; $w++) {
            $first = 2 + $warmups + $w * $perWindow
            $idx = $first..($first + $perWindow - 1)
            $compute = ($idx | ForEach-Object { ($replies[$_] | ConvertFrom-Json).compute_ms } | Measure-Object -Sum).Sum
            $wallSum = ($idx | ForEach-Object { $wall[$_] } | Measure-Object -Sum).Sum
            $loss = ($replies[$idx[-1]] | ConvertFrom-Json).loss
            $rows += [pscustomobject]@{process=$n;recompute=$recompute;window=$w+1;status='ok';steps=$perWindow
                compute_ms_per_step=[math]::Round($compute/$perWindow,3);wall_ms_per_step=[math]::Round($wallSum/$perWindow,3)
                last_loss=$loss;workspace_bytes=$plan.cuda.workspace;activations_bytes=$plan.cuda.activations
                clocks_before=$before;clocks_after=$after}
        }
    }
} finally { $env:Path = $old }
$rows | Export-Csv "$dir/windows.csv" -NoTypeInformation
$meta.idle_guard_retries = $retries
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
$meta | ConvertTo-Json | Set-Content "$dir/manifest.json"
$rows | Format-Table process,recompute,window,status,compute_ms_per_step,wall_ms_per_step,last_loss | Out-String | Write-Host
exit 0
