#Requires -Version 7.4
# Rebuild the CLI and workers first. Run without concurrent training.
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
$cli = "$root/bloodtorch.exe"
$dir = (New-Item -ItemType Directory "$root/runs/memory-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$revision = git -C $root rev-parse HEAD
if ($LASTEXITCODE) { throw 'Unknown revision' }
$metadata = [ordered]@{
    schema=1; revision=$revision; dirty=[bool](git -C $root status --porcelain)
    training_sources_dirty=[bool](git -C $root status --porcelain -- '*.blood' '*.ps1')
    started_utc=[datetime]::UtcNow.ToString('o'); gpu_requested=[bool]$Gpu
    blood=& "$root/.tools/bin/blood.exe" --version
    cpu=(Get-CimInstance Win32_Processor).Name.Trim(); seed=42; rate=0.002; workers=4
    train_sha256=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes('Blue sails on a quiet sea. '*64)))
}
if ($Gpu) {
    $metadata.gpu = nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total --format=csv,noheader
    if ($LASTEXITCODE) { throw 'Missing GPU' }
}
$metadata | ConvertTo-Json | Set-Content "$dir/manifest.json"
function Get-DeviceUsage {
    $used = nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits
    if ($LASTEXITCODE -or $used -notmatch '^\d+$') { throw 'Missing GPU reading' }
    [long]$used
}
function Send-Request($Process,$Request) {
    $Process.StandardInput.WriteLine(($Request | ConvertTo-Json -Compress))
    $line = $Process.StandardOutput.ReadLineAsync().WaitAsync([timespan]::FromSeconds(120)).GetAwaiter().GetResult()
    if (!$line) { throw 'Missing worker reply' }
    $line | ConvertFrom-Json
}
function Measure-Worker([string]$Size,[string]$Device) {
    $start = [Diagnostics.ProcessStartInfo]::new("$root/runs/bloodtorch-$Device.exe")
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $gpuBefore = $null
    $gpuPeak = $null
    $gpuDelta = $null
    $samples = @()
    if ($Device -eq 'cuda') {
        $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
        $start.Environment['PATH'] = "$cuda\bin\x86_64;$cuda\bin;$env:PATH"
        $start.Environment['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        $start.Environment['CUDA_VISIBLE_DEVICES'] = '0'
        $gpuBefore = Get-DeviceUsage
    }
    $proc = [Diagnostics.Process]::Start($start)
    try {
        $intro = Send-Request $proc @{size=$Size;docs=@('Blue sails on a quiet sea. '*64);workers=4;seed=42}
        if (!$intro.params -or ($Device -eq 'cpu') -ne ($intro.device -eq 'cpu')) { throw 'Unexpected backend' }
        $plan = Send-Request $proc @{op='plan'}
        $dry = & $cli plan $Size 16 128 257 4 | ConvertFrom-Json
        if ($LASTEXITCODE -or $dry.config.params -ne $intro.params -or
            ($plan | ConvertTo-Json -Compress) -ne ($dry.plan | ConvertTo-Json -Compress)) { throw 'Plan mismatch' }
        if ($Device -eq 'cuda') { $samples += Get-DeviceUsage }
        $first = Send-Request $proc @{op='step';rate=0.002}
        if ($Device -eq 'cuda') { $samples += Get-DeviceUsage }
        $proposal = @{op='context';context=256}
        if ($Device -eq 'cuda') { $proposal.device_budget_bytes = 1 } else { $proposal.host_budget_bytes = 1 }
        $refusal = Send-Request $proc $proposal
        $invalid = Send-Request $proc @{op='context';context=0}
        $second = Send-Request $proc @{op='step';rate=0.002}
        if ($first.step -ne 1 -or $refusal.error -ne 'memory_budget' -or $invalid.error -ne 'unsupported_context' -or
            $second.step -ne 2 -or $second.rows.Count -ne 16 -or ![double]::IsFinite($second.loss) -or $second.loss -le 0) {
            throw 'Refusal damaged session'
        }
        if ($Device -eq 'cuda') {
            $samples += Get-DeviceUsage
            $gpuPeak = ($samples | Measure-Object -Maximum).Maximum
            $gpuDelta = ($gpuPeak-$gpuBefore)*1MB
        }
        $proc.Refresh()
        $peak = $proc.PeakWorkingSet64
        if ($peak -le 0) { throw 'Missing working set' }
        $proc.StandardInput.WriteLine('quit')
        if (!$proc.WaitForExit(15000) -or $proc.ExitCode) { throw 'Worker cleanup failed' }
        [pscustomobject]@{
            size=$Size;device=$intro.device;params=$intro.params
            estimated_host_bytes=$(if ($Device -eq 'cpu') { $plan.cpu.estimated_peak } else { $plan.cuda.host_total })
            host_peak_working_set_bytes=$peak
            cuda_arena_bytes=$(if ($Device -eq 'cuda') { $plan.cuda.workspace })
            gpu_before_mib=$gpuBefore; gpu_samples_mib=$samples -join ','; gpu_peak_delta_bytes=$gpuDelta
            step1_loss=$first.loss;refusal=$refusal.error;step2_loss=$second.loss
        }
    } finally {
        if (!$proc.HasExited) { $proc.Kill($true) }
        $proc.Dispose()
    }
}
foreach ($shape in '0x32 16 128 257','small 0 128 257','small 65536 1 65536','small 1 18446744073709551615 257') {
    $values = $shape.Split(' ')
    $null = & $cli plan @values 4 2>&1
    if (!$LASTEXITCODE) { throw "Invalid plan accepted $shape" }
}
$refused = '{"docs":["test"],"host_budget_bytes":1}' | & "$root/runs/bloodtorch-cpu.exe" 2>&1 | Out-String
if (!$LASTEXITCODE -or $refused -notlike '*Insufficient memory budget*') { throw 'Tiny initial budget accepted' }
$cases = @('small 16 128 257','3x96 16 128 257','8x320 16 128 257','10x512 16 128 257',
    '12x672 16 128 257','16x800 16 128 257','small 8 256 257','small 4 512 257',
    'small 2 1024 257','small 1 2048 257','small 1 4096 257','small 16 128 1024',
    'small 16 128 4096','small 16 128 8192','small 16 128 32768','small 8 256 768 4 memory teacher')
foreach ($case in $cases) {
    $values = $case.Split(' ')
    if ($values.Count -eq 4) { $values += '4' }
    $json = & $cli plan @values
    if ($LASTEXITCODE -or !($json | ConvertFrom-Json).plan.parameters) { throw "Dry run failed $case" }
    $json | Add-Content "$dir/plans.jsonl"
}
$devices = @('cpu')
if ($Gpu) { $devices += 'cuda' }
foreach ($device in $devices) {
    foreach ($size in 'small','3x96') {
        if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
            throw 'Competing training process'
        }
        $row = Measure-Worker $size $device
        if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
            throw 'Concurrent trainer detected'
        }
        $row | Export-Csv "$dir/observed.csv" -Append
        $row
    }
}
$metadata.finished_utc = [datetime]::UtcNow.ToString('o')
$metadata | ConvertTo-Json | Set-Content "$dir/manifest.json"
