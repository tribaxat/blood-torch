#Requires -Version 7.4
# Build the worker first. Use -Gpu for a separate, single-device run.
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/vocabulary-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Evidence in runs/$(Split-Path $dir -Leaf)"
$device = if ($Gpu) { 'cuda' } else { 'cpu' }
$worker = "$root/runs/bloodtorch-$device.exe"
$utf8 = [Text.UTF8Encoding]::new($false)
$line = (0..34999 | ForEach-Object { ' word{0:d5}' -f $_ }) -join ''
$docs = @($line,$line)
$held = ' word00042 word24135 word00789 word03456 word24242 word11111 word32999 word15678 café Ča 你好 🩸'
function Get-Digest([string]$Text) {
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($utf8.GetBytes($Text)))
}
$manifest = [ordered]@{
    revision=(git -C $root rev-parse HEAD);dirty=[bool](git -C $root status --porcelain)
    worker_sha256=(Get-FileHash $worker).Hash; blood=(& "$root/.tools/bin/blood.exe" --version)
    device=$device;cpu=(Get-CimInstance Win32_Processor).Name.Trim()
    train_sha256=(Get-Digest $line);train_copies=2;train_utf8_bytes=2*$utf8.GetByteCount($line)
    held_sha256=(Get-Digest $held);held_utf8_bytes=$utf8.GetByteCount($held)
    seed=42;rate=0.002;size='1x32';rows=1;context=128;workers=1;dtype='fp32';memory=$false
}
if ($Gpu) { $manifest.gpu = nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total --format=csv,noheader }
$manifest | ConvertTo-Json | Set-Content "$dir/manifest.json"
function Get-DeviceMiB {
    $n = nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits
    if ($n -notmatch '^\d+$') { throw 'Missing GPU sample' }
    [long]$n
}
function Send-Request($Request) {
    $proc.StandardInput.WriteLine(($Request | ConvertTo-Json -Compress -Depth 5))
    $reply = $proc.StandardOutput.ReadLineAsync().WaitAsync([timespan]::FromSeconds(120)).GetAwaiter().GetResult()
    if (!$reply) { throw "Missing $($Request.op) reply" }
    $reply | Add-Content "$dir/$V.jsonl"
    ConvertFrom-Json -InputObject $reply
}
function Test-Vocabulary([int]$V) {
    $start = [Diagnostics.ProcessStartInfo]::new($worker)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.StandardInputEncoding = $utf8
    $start.StandardOutputEncoding = $utf8
    $samples = @()
    if ($Gpu) {
        $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
        $start.Environment['PATH'] = "$cuda\bin\x86_64;$cuda\bin;$env:PATH"
        $start.Environment['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        $start.Environment['CUDA_VISIBLE_DEVICES'] = '0'
        $samples += Get-DeviceMiB
    }
    $proc = [Diagnostics.Process]::Start($start)
    try {
        $open = Send-Request @{size='1x32';docs=$docs;merges=$V-257;workers=1;rows=1;seed=42}
        if ($open.vocab -ne $V -or $open.starts.Count -ne 3 -or ($open.device -eq 'cpu') -eq [bool]$Gpu) {
            throw 'Incorrect tokenizer or device'
        }
        $plan = Send-Request @{op='plan'}
        if ($plan.cpu.logits -ne 512*$V -or $plan.cuda.logits -ne 1024*$V) { throw 'Incorrect logits budget' }
        if ($Gpu) { $samples += Get-DeviceMiB }
        $stream = Send-Request @{op='stream'}
        if ($stream.Count -ne $open.starts[2] -or $stream[$open.starts[1]] -ne 256) { throw 'Broken boundaries' }
        $at = if ($V -eq 257) { 0 } else { [Array]::IndexOf($stream,[long]($V-1))-1 }
        if ($at -lt 0) { throw 'Last vocabulary token missing' }
        $bad = @(0)*129
        $bad[128] = $V
        if ((Send-Request @{op='step';windows=$bad}).error -ne 'invalid_token') { throw 'Accepted invalid ID' }
        $one = Send-Request @{op='step';offsets=@($at);rate=0.002}
        $resume = "$dir/$V.btr"
        $model = "$dir/$V.bt"
        $null = Send-Request @{op='save';versioned=$true;resume=$true;path=$resume}
        $null = Send-Request @{op='save';versioned=$true;path=$model}
        $sample = @{op='generate';prompt=' word00001';length=3;temperature=0.8;seed=91}
        $generated = Send-Request $sample
        $step = @{op='step';rate=0.002}
        $two = Send-Request $step
        if ($Gpu) { $samples += Get-DeviceMiB }
        $proc.Refresh()
        $peak = $proc.PeakWorkingSet64
        $score = Send-Request @{op='score';docs=@($held)}
        if ($one.step -ne 1 -or $two.step -ne 2 -or $one.targets -ne 128 -or $two.targets -ne 128 -or
            $score.bytes -ne $manifest.held_utf8_bytes -or $score.bits -le 0 -or ![double]::IsFinite($score.bits)) {
            throw 'Training or held-out scoring failed'
        }
        $null = Send-Request @{op='save';versioned=$true;resume=$true;path="$dir/$V-end.btr"}
        # Same geometry and valid ranks, different first merge. Byte 255 is absent from the ASCII training set.
        if ($V -gt 257) {
            $bytes = [IO.File]::ReadAllBytes($resume)
            if ([BitConverter]::ToUInt32($bytes,12) -band 4) { $bytes[52] = 255 } else { throw 'Expected row extension' }
            [IO.File]::WriteAllBytes("$dir/$V-other.btr",$bytes)
            if ((Send-Request @{op='restore';path="$dir/$V-other.btr"}).error -ne 'snapshot_tokenizer') {
                throw 'Mismatched tokenizer accepted'
            }
        }
        $restore = Send-Request @{op='restore';path=$resume}
        $again = Send-Request $step
        $null = Send-Request @{op='save';versioned=$true;resume=$true;path="$dir/$V-replay.btr"}
        if ($restore.step -ne 1 -or $again.step -ne 2 -or [math]::Abs($again.loss-$two.loss) -gt 0.0001 -or
            ![double]::IsFinite($again.loss) -or (!$Gpu -and (Get-FileHash "$dir/$V-end.btr").Hash -ne (Get-FileHash "$dir/$V-replay.btr").Hash)) {
            throw 'Resume mismatch'
        }
        $probe = @{op='encode';docs=@('',' word00001',$held)}
        $ids = Send-Request $probe
        $proc.StandardInput.WriteLine('quit')
        if (!$proc.WaitForExit(15000) -or $proc.ExitCode) { throw 'Worker failed' }
        $proc.Dispose()
        $proc = [Diagnostics.Process]::Start($start)
        # Inference reload is separate from the process used for the peak working set.
        $reload = Send-Request @{docs=$docs;base=$model;rows=1;workers=1}
        $decoded = Send-Request $probe
        $regenerated = Send-Request $sample
        if (!$generated.PSObject.Properties['text'] -or $generated.text -cne $regenerated.text) { throw 'Generation mismatch' }
        if ($reload.vocab -ne $V -or ($ids.ids -join ',') -ne ($decoded.ids -join ',') -or
            $ids.ids[0] -ne 256 -or $ids.ids[1] -ne 256) { throw 'Inference tokenizer mismatch' }
        $teacher = Send-Request @{op='teacher';docs=$docs;path=$model}
        $kl = Send-Request @{op='fit';steps=2;rate=0.002}
        if ($teacher -le 129 -or $kl.steps -ne 2 -or ![double]::IsFinite($kl.loss)) { throw 'Teacher replay failed' }
        $proc.StandardInput.WriteLine('quit')
        if (!$proc.WaitForExit(15000) -or $proc.ExitCode) { throw 'Reload failed' }
        [pscustomobject]@{
            device=$device;vocab=$V;params=$open.params;stream_tokens=$stream.Count
            train_targets=$one.targets+$two.targets;train_bytes=$one.bytes+$two.bytes
            loss1=$one.loss;loss2=$two.loss;replay=$again.loss;teacher_kl=$kl.loss
            held_targets=$score.tokens;held_bytes=$score.bytes;bits_per_byte=$score.bits
            host_peak_bytes=$peak;cuda_workspace_bytes=$plan.cuda.workspace
            gpu_samples_mib=$samples -join ',';gpu_delta_mib=$(if ($Gpu) { ($samples[1..2] | Measure-Object -Maximum).Maximum-$samples[0] })
        }
    } finally {
        if (!$proc.HasExited) { $proc.Kill($true) }
        $proc.Dispose()
    }
}
foreach ($vocab in 257,4096,8192,32768) {
    $row = Test-Vocabulary $vocab
    $row | Export-Csv -Append -LiteralPath "$dir/results.csv"
    $row
}
