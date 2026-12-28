#Requires -Version 7.4
# Opt-in CUDA comparison. Build gpu/build.ps1 first and run without other trainers.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/attention-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$meta = [ordered]@{
    revision=git -C $root rev-parse HEAD
    dirty=[bool](git -C $root status --porcelain)
    started_utc=[datetime]::UtcNow.ToString('o')
    blood=& "$root/.tools/bin/blood.exe" --version
    cpu=(Get-CimInstance Win32_Processor).Name.Trim()
    gpu=nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader
    stories_sha256=(Get-FileHash "$root/stories.blood").Hash
    rng_sha256=(Get-FileHash "$root/random.blood").Hash
    validation_seed=38179; validation_documents=32; training_seed=51037; training_documents=2048
    dtype='fp32'; vocab=257; memory=$false; seed=42; rate=0.003
    warmups=5; windows=3; updates_per_window=20
    max_loss_error=0.0001; max_gradient_error=0.00005; max_weight_error=0.0005; max_norm_error=0.0005
}
$meta | ConvertTo-Json | Set-Content "$dir/manifest.json"
$cases = @(foreach ($t in 128,256,512,1024,2048,4096) { @{model='1x32';rows=1;context=$t} })
$cases += @{model='small';rows=3;context=544}
$cases += @{model='small';rows=16;context=128}
$flip = $false
foreach ($case in $cases) {
    $modes = if ($flip) { 'tiled','square' } else { 'square','tiled' }
    $flip = !$flip
    $inputHash = $null
    foreach ($mode in $modes) {
        if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
            throw 'Competing trainer'
        }
        $size = $case.model
        $rows = $case.rows
        $t = $case.context
        $log = "$dir/$size-$rows-$t-$mode.txt"
        $fixture = "$dir/$size-$rows-$t-$mode.bin"
        $lines = @(& "$root/gpu/run.ps1" attention $size $rows $t $mode $fixture | Tee-Object -FilePath $log)
        $hash = (Get-FileHash -LiteralPath $fixture).Hash
        if ($inputHash -and $hash -ne $inputHash) { throw "Mismatched fixture in $log" }
        $inputHash = $hash
        if ($lines.Count -ne 8 -or $lines[0] -notlike "* size=$size *batch=$rows context=$t vocab=257 memory=false fp32 seed=42" -or
            $lines[1] -ne "attention=$mode") { throw "Incomplete output in $log" }
        $results = @{}
        foreach ($pair in [regex]::Matches(($lines -join ' '),'([a-z_]+)=([^\s]+)')) { $results[$pair.Groups[1].Value] = $pair.Groups[2].Value }
        $peak = [long]$results.free_before - [long](($results.free_prepared,$results.free_first,$results.free_last |
            ForEach-Object { [long]$_ } | Measure-Object -Minimum).Minimum)
        if ([long]$results.workspace_bytes -le 0 -or !$results.held_out -or $peak -le 0) { throw "Missing measurements in $log" }
        foreach ($i in 0..2) {
            if ($lines[$i+4] -notmatch '^step=(\d+) window_ns=(\d+) loss=(\S+)$' -or
                [int]$Matches[1] -ne (25+20*$i)) { throw "Missing window in $log" }
            $ns = [long]$Matches[2]
            [pscustomobject]@{
                model=$size; rows=$rows; context=$t; vocab=257; dtype='fp32'; mode=$mode
                window=$i+1; ns=$ns; targets_s=[math]::Round($rows*$t*20e9/$ns)
                train_nats=$Matches[3]; held_out_nats=$results.held_out
                workspace_bytes=$results.workspace_bytes; sampled_peak_delta_bytes=$peak
                cpu_loss=$results.cpu_loss; gpu_loss=$results.gpu_loss; max_grad_diff=$results.max_grad_diff
                cpu_norm=$results.cpu_norm; gpu_norm=$results.gpu_norm
                free_before=$results.free_before; free_prepared=$results.free_prepared
                free_first=$results.free_first; free_last=$results.free_last; sha256=$hash
                changed_suffix_diff=$results.changed_suffix_diff
                max_weight_diff=$results.max_weight_diff; prefix_diff=$results.prefix_diff; other_diff=$results.other_row_diff
            } | Export-Csv "$dir/windows.csv" -Append
        }
        Write-Host "$size $rows x $t $mode $peak"
    }
}
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
$meta | ConvertTo-Json | Set-Content "$dir/manifest.json"
