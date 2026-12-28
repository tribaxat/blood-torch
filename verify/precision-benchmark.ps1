#Requires -Version 7.4
# Explicit CUDA run. Keep the GPU and CPU otherwise idle.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/precision-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$meta = [ordered]@{
    revision=git -C $root rev-parse HEAD
    dirty=[bool](git -C $root status --porcelain)
    started_utc=[datetime]::UtcNow.ToString('o')
    blood=& "$root/.tools/bin/blood.exe" --version
    cpu=(Get-CimInstance Win32_Processor).Name.Trim()
    gpu=nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader
    size='small'; layers=2; width=64; rows=16; context=128; vocab=257; seed=42; rate=0.003
    training_seed=51037; training_docs=2048; validation_seed=38179; validation_docs=32
    rounds=3; warmups=5; windows=4; updates_per_window=50; storage='fp32'
    max_gradient_error=0.005; max_relative_l2=0.02; max_first_loss_error=0.003
    max_final_heldout_difference=0.15
}
$meta | ConvertTo-Json | Set-Content "$dir/manifest.json"
$modes = 'fp32','bf16','fp16'
$fixtureHash = $null
foreach ($round in 1..3) {
    $scores = @{}
    foreach ($offset in 0..2) {
        $dtype = $modes[($offset+$round-1)%3]
        if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
            throw 'Competing trainer'
        }
        $fixture = "$dir/$round-$dtype.bin"
        $log = "$dir/$round-$dtype.txt"
        $lines = @(& "$root/gpu/run.ps1" precision small $dtype $fixture | Tee-Object -FilePath $log)
        $hash = (Get-FileHash $fixture).Hash
        if ($fixtureHash -and $fixtureHash -ne $hash) { throw 'Unmatched FP32 fixtures' }
        $fixtureHash = $hash
        if ($lines.Count -ne 8 -or $lines[0] -notlike "*size=small dtype=$dtype storage=fp32 *rows=16 context=128 vocab=257*") {
            throw "Invalid precision trial $log"
        }
        $result = @{}
        foreach ($pair in [regex]::Matches(($lines[0,1,7] -join ' '),'([a-z_0-9]+)=([^\s]+)')) { $result[$pair.Groups[1].Value] = $pair.Groups[2].Value }
        $peak = [long]$result.free_before - [long](($result.free_prepared,$result.free_first,$result.free_last |
            ForEach-Object { [long]$_ } | Measure-Object -Minimum).Minimum)
        $expected = if ($dtype -eq 'fp32') { 0 } else { 24 }
        if ($peak -le 0 -or [int]$result.mma_products -ne $expected) { throw 'Missing memory or dispatch samples' }
        foreach ($i in 0..4) {
            if ($lines[2+$i] -notmatch '^step=(\d+) train=(\S+) held_out=(\S+) window_ns=(\d+) mma_products=(\d+)$' -or
                [int]$Matches[1] -ne (5+50*$i) -or [int]$Matches[5] -ne $expected) { throw "Invalid window in $log" }
            $ns = [long]$Matches[4]
            $scores[$dtype] = [double]$Matches[3]
            [pscustomobject]@{
                round=$round; size='small'; rows=16; context=128; vocab=257; dtype=$dtype
                storage='fp32'; loss_scale=$result.scale; mma_products=$Matches[5]
                step=$Matches[1]; train_nats=$Matches[2]; held_out_nats=$Matches[3]; ns=$ns
                targets_s=$(if ($i) { [math]::Round(102400e9/$ns) })
                workspace_bytes=$result.workspace; sampled_peak_delta_bytes=$peak
                fp32_loss=$result.fp32_loss; first_loss=$result.loss; max_grad_diff=$result.max_grad_diff
                relative_l2=$result.relative_l2; free_before=$result.free_before; free_prepared=$result.free_prepared
                free_first=$result.free_first; free_last=$result.free_last
            } | Export-Csv "$dir/windows.csv" -Append
        }
        Write-Host "$round $dtype grad=$($result.max_grad_diff) peak=$peak held_out=$($scores[$dtype])"
    }
    foreach ($dtype in 'bf16','fp16') {
        if ([math]::Abs($scores[$dtype]-$scores.fp32) -gt $meta.max_final_heldout_difference) { throw 'Held-out divergence' }
    }
}
$meta.fixture_sha256 = $fixtureHash
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
$meta | ConvertTo-Json | Set-Content "$dir/manifest.json"
