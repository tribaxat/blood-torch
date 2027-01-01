#Requires -Version 7.4
# Large continuation files (#134, docs/snapshots.md#limits-and-recovery). The CPU worker opens a generated 24x2048 model at
# vocabulary 257 (1,209,128,960 parameters), trains two steps with a moving average, so that weights, both moments and the
# average all differ, and saves a BTR3 file of 19,346,063,428 bytes. A new process reloads it and saves it again. The two
# files must be byte-identical and the reloaded logits must equal the live ones, which covers vector data across every
# 2^32-byte offset of the file. Local only, never in CI: it needs the CPU worker build (runtime/build.ps1), 2 files of free
# disk plus 4 GiB on the runs volume and 20 bytes per parameter plus 2 GiB of free memory (about 26 GB). Hold the bigmem
# lock and run it alone. Output goes to a new folder in runs/, which keeps result.json; both large files are deleted.
# The memory bounds are stated here and in docs/snapshots.md before the first run:
#   reload: peak private bytes of the reading worker <= 16*P (the four vectors it must hold) + B + 256 MiB, where B is the
#           peak private bytes of a worker that opens the 1x32 control with the same documents;
#   save:   the reading worker's peak private bytes grow by at most 64 MiB during its save (it stages one 64 KiB chunk).
# The reader maps the file. Mapped pages are file-backed, so the peak working set is recorded and not bounded.
param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$worker = "$root/runs/bloodtorch-cpu.exe"
if (!(Test-Path $worker)) { throw 'Build the CPU worker first: pwsh -NoProfile -File runtime/build.ps1' }
$dir = (New-Item -ItemType Directory "$root/runs/snapshot-large-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"
$MiB = 1MB
$params = [uint64]1209128960
# Versioned BTR3 with an explicit row count: 52-byte header, no merges, four vectors, two counters.
$length = [uint64](52+16*$params+16)
$docs = @('A little tree. '*64)
$opening = [ordered]@{docs=$docs;seed=42;workers=1;context=128;rows=1;snapshot_budget_bytes=$length}

function Start-Worker {
    $start = [Diagnostics.ProcessStartInfo]::new($worker)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    [Diagnostics.Process]::Start($start)
}
function Send-Request($Proc, $Request, [int]$Minutes = 60) {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $Proc.StandardInput.WriteLine((ConvertTo-Json -InputObject $Request -Compress -Depth 8))
    $task = $Proc.StandardOutput.ReadLineAsync()
    if (!$task.Wait([timespan]::FromMinutes($Minutes))) { throw "No reply within $Minutes minutes" }
    if ($null -eq $task.Result) { throw "The worker ended with exit $($Proc.ExitCode)" }
    $reply = $task.Result | ConvertFrom-Json
    if ($null -ne $reply.error) { throw "Refused: $($task.Result)" }
    [pscustomobject]@{ text = $task.Result; reply = $reply; seconds = [math]::Round($clock.Elapsed.TotalSeconds,1) }
}
function Read-Peaks($Proc) {
    $Proc.Refresh()
    [ordered]@{ peak_private = [uint64]$Proc.PeakPagedMemorySize64; peak_working_set = [uint64]$Proc.PeakWorkingSet64 }
}
function Stop-Worker($Proc) {
    $Proc.StandardInput.WriteLine('quit')
    $Proc.StandardInput.Close()
    if (!$Proc.WaitForExit(600000)) { throw 'The worker did not exit' }
    if ($Proc.ExitCode) { throw "The worker exited with $($Proc.ExitCode)" }
}

$os = Get-CimInstance Win32_OperatingSystem
$volume = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($dir))
$freeMemory = [uint64]$os.FreePhysicalMemory*1024
$needDisk = 2*$length+4GB
$needMemory = 20*$params+2GB
if ($volume.AvailableFreeSpace -lt $needDisk) { throw "Needs $needDisk bytes of free disk, $($volume.AvailableFreeSpace) available" }
if ($freeMemory -lt $needMemory) { throw "Needs $needMemory bytes of free memory, $freeMemory available" }
$meta = [ordered]@{
    issue = 134
    revision = git -C $root rev-parse HEAD
    dirty = [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
    blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
    worker_sha256 = (Get-FileHash $worker).Hash
    os = [Environment]::OSVersion.VersionString
    cpu = (Get-CimInstance Win32_Processor).Name.Trim()
    memory_total = [uint64](Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    memory_free_before = $freeMemory
    disk_free_before = [uint64]$volume.AvailableFreeSpace
    file_system = $volume.DriveFormat
    shape = '24x2048, vocabulary 257, context 128, rows 1, workers 1, seed 42'
    parameters = $params
    file_bytes = $length
    bound_reload_private = '16*parameters + control peak private + 256 MiB'
    bound_save_growth = '64 MiB'
}
$a = "$dir/first.btr"
$b = "$dir/second.btr"
$logitsRequest = @{op='logits';ids=@(65,32,108,105,116,116,108,101)}
try {
    # The control: the same documents in the smallest model.
    $proc = Start-Worker
    try {
        $control = $opening.Clone()
        $control.size = '1x32'
        $null = Send-Request $proc $control
        $meta.control = Read-Peaks $proc
        Stop-Worker $proc
    } finally { if (!$proc.HasExited) { $proc.Kill($true) }; $proc.Dispose() }

    # The writer: two steps with a moving average, the live logits and the first save.
    $proc = Start-Worker
    try {
        $open = $opening.Clone()
        $open.size = '24x2048'
        $o = Send-Request $proc $open
        if ([uint64]$o.reply.params -ne $params) { throw "Expected $params parameters, got $($o.reply.params)" }
        $s1 = Send-Request $proc @{op='step';rate=0.002;ema=0.5}
        $s2 = Send-Request $proc @{op='step';rate=0.002;ema=0.5}
        $live = Send-Request $proc $logitsRequest
        $save = Send-Request $proc @{op='save';path=$a;resume=$true;versioned=$true}
        $meta.writer = [ordered]@{
            open_seconds = $o.seconds; step_seconds = @($s1.seconds,$s2.seconds); losses = @($s1.reply.loss,$s2.reply.loss)
            save_seconds = $save.seconds; step = $save.reply.step
        } + (Read-Peaks $proc)
        Stop-Worker $proc
    } finally { if (!$proc.HasExited) { $proc.Kill($true) }; $proc.Dispose() }
    if ((Get-Item $a).Length -ne $length) { throw "First file has $((Get-Item $a).Length) bytes, expected $length" }

    # The reader: a new process restores the file, reports the same logits and saves it again.
    $proc = Start-Worker
    try {
        $again = $opening.Clone()
        $again.base = $a
        $again.resume = $true
        $o = Send-Request $proc $again
        if ([uint64]$o.reply.params -ne $params -or $o.reply.step -ne 2) { throw "Reload reported $($o.reply.params) parameters at step $($o.reply.step)" }
        $reloaded = Send-Request $proc $logitsRequest
        $before = Read-Peaks $proc
        $save = Send-Request $proc @{op='save';path=$b;resume=$true;versioned=$true}
        $after = Read-Peaks $proc
        $meta.reader = [ordered]@{
            open_seconds = $o.seconds; save_seconds = $save.seconds
            before_save = $before; after_save = $after
        }
        Stop-Worker $proc
    } finally { if (!$proc.HasExited) { $proc.Kill($true) }; $proc.Dispose() }

    $meta.sha256_first = (Get-FileHash $a).Hash
    $meta.sha256_second = (Get-FileHash $b).Hash
    $meta.logits_equal = $live.text -ceq $reloaded.text
    $meta.files_equal = $meta.sha256_first -eq $meta.sha256_second -and (Get-Item $b).Length -eq $length
    $reloadLimit = 16*$params+$meta.control.peak_private+256*$MiB
    $growth = [int64]$meta.reader.after_save.peak_private-[int64]$meta.reader.before_save.peak_private
    $meta.reload_private_limit = [uint64]$reloadLimit
    $meta.save_growth = $growth
    $meta.reload_within_bound = $meta.reader.before_save.peak_private -le $reloadLimit
    $meta.save_within_bound = $growth -le 64*$MiB
    $meta.finished_utc = [datetime]::UtcNow.ToString('o')
} finally {
    foreach ($f in @($a,$b)) { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f } }
    Get-ChildItem -LiteralPath $dir -Filter '*.tmp' -File | Remove-Item
    $meta | ConvertTo-Json -Depth 6 | Set-Content "$dir/result.json" -Encoding utf8
}
Write-Output (Get-Content "$dir/result.json" -Raw)
if (!$meta.files_equal) { throw 'The reloaded state saved a different file' }
if (!$meta.logits_equal) { throw 'The reloaded logits differ' }
if (!$meta.reload_within_bound) { throw "Reload peak private $($meta.reader.before_save.peak_private) exceeds $reloadLimit" }
if (!$meta.save_within_bound) { throw "The save grew peak private by $growth bytes" }
Write-Output "Large snapshot: $length bytes written, reloaded and written again identically within the stated bounds"
