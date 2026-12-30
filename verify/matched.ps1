#Requires -Version 7.4
param([Parameter(Mandatory)][string]$ReferencePython)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=Split-Path -Parent $PSScriptRoot
$dir=(New-Item -ItemType Directory "$root/runs/matched-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$info=[ordered]@{
    revision=git -C $root rev-parse HEAD; dirty=[bool](git -C $root status --porcelain)
    started_utc=[datetime]::UtcNow.ToString('o')
    blood=& "$root/.tools/bin/blood.exe" --version; python=& $ReferencePython --version
    worker_sha256=(Get-FileHash "$root/runs/bloodtorch-cuda.exe").Hash
    gpu=nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total --format=csv,noheader
    cpu=(Get-CimInstance Win32_Processor).Name.Trim(); dtype='fp32'; status='running'
}
$info | ConvertTo-Json | Set-Content "$dir/manifest.json"
foreach ($size in 'small','8x320') {
    foreach ($seed in 42,73,91) {
        $reference=$null
        $modes=if ($seed -eq 73) { 'worker','worker-cuda','eager','graph' } else { 'worker','worker-cuda','graph','eager' }
        foreach ($mode in $modes) {
            if (Get-Process -Name bloodtorch-cpu,bloodtorch-cuda,bloodtorch-gpu,bloodtorch -ErrorAction SilentlyContinue) {
                throw 'Concurrent trainer detected'
            }
            $timer=[Diagnostics.Stopwatch]::StartNew()
            & $ReferencePython -B "$root/verify/matched.py" $mode $size $seed $dir
            $timer.Stop()
            $report=Get-Content -Raw "$dir/$size-$seed/$mode.json" | ConvertFrom-Json
            if (!$reference) { $reference=$report }
            if ($report.batch_sha256 -ne $reference.batch_sha256 -or $report.checkpoint_sha256 -ne $reference.checkpoint_sha256 -or
                $report.validation_sha256 -ne $reference.validation_sha256 -or $report.windows.Count -ne 8 -or
                [math]::Abs($report.first_loss-$reference.first_loss) -ge 0.0001 -or
                [math]::Abs($report.initial_bits-$reference.initial_bits) -ge 0.0001) { throw 'Unmatched trial' }
            $steady = $report.windows[2..7]
            $targets=24*128*$report.rows
            $row=[pscustomobject]@{
                size=$size;seed=$seed;mode=$mode;command_ms=$timer.Elapsed.TotalMilliseconds
                targets_s=[math]::Round($targets*1000/($steady.train_ms|Measure-Object -Sum).Sum)
                device_targets_s=[math]::Round($targets*1000/($steady.compute_ms|Measure-Object -Sum).Sum)
                quality_ms=$report.time_to_4_bits_ms;final_bits=$report.windows[-1].bits_per_byte
                sampled_delta_mib=($report.windows.delta_mib|Measure-Object -Maximum).Maximum
            }
            $row | Export-Csv "$dir/trials.csv" -Append
        }
    }
}
$info.status='complete'
$info.finished_utc=[datetime]::UtcNow.ToString('o')
$info | ConvertTo-Json | Set-Content "$dir/manifest.json"
