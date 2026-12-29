#Requires -Version 7.4
# Dot-source in a PowerShell host. One complete UTF-8 document per shard.
# The host supplies the manifest. No paths or document text enter a checkpoint.
function Get-BloodDigest([byte[]]$Bytes) {
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($Bytes))
}

function Read-BloodShard([string]$Directory, $Shard) {
    $name = [string]$Shard.name
    if ($name -notmatch '^[a-z0-9_-][a-z0-9_.-]{0,126}\.txt$') { throw 'A shard must be a local .txt leaf' }
    $path = Join-Path $Directory $name
    if (![IO.File]::Exists($path)) { throw "Missing shard $name" }
    if ([IO.File]::GetAttributes($path) -band [IO.FileAttributes]::ReparsePoint) { throw "Linked shard $name" }
    $file = [IO.File]::Open($path,'Open','Read','Read')
    try {
        if ($file.Length -lt 1 -or $file.Length -gt 4194304) { throw "Shard must contain 1..4194304 bytes ($name)" }
        $bytes = [byte[]]::new($file.Length)
        $file.ReadExactly($bytes,0,$bytes.Length)
    } finally { $file.Dispose() }
    if ((Get-BloodDigest $bytes) -cne $Shard.sha256) { throw "Changed shard $name" }
    $utf8 = [Text.UTF8Encoding]::new($false,$true)
    $null = $utf8.GetCharCount($bytes)
    if ($bytes.Length -ge 3 -and $bytes[0] -eq 239 -and $bytes[1] -eq 187 -and $bytes[2] -eq 191) {
        throw "UTF-8 BOM not supported in $name"
    }
    return ,$bytes
}

function Get-BloodOrder([int]$Count,[long]$Seed,[int]$Epoch) {
    # Fisher-Yates using a per-pass Park-Miller stream. Epoch 0 starts at Seed.
    $state = 1+(($Seed-1+[long]$Epoch*104729)%2147483646)
    $order = [int[]](0..($Count-1))
    for ($i=$Count-1;$i -gt 0;$i--) {
        $state = ($state*48271)%2147483647
        $j = $state%($i+1)
        $order[$i],$order[$j] = $order[$j],$order[$i]
    }
    return ,$order
}

function Open-BloodStream {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Directory,
        [Parameter(Mandatory)]$Manifest,
        [ValidateSet(128,256,512)][int]$Context=128,
        [ValidateRange(1,512)][int]$Rows=16,
        $Cursor
    )
    if ($Rows*$Context -gt 65536 -or $Manifest.version -ne 1 -or $Manifest.tokenizer -cne 'byte257' -or
        "$($Manifest.seed)" -notmatch '^[1-9][0-9]{0,9}$' -or [long]$Manifest.seed -ge 2147483647 -or
        $Manifest.train.Count -lt 1 -or $Manifest.validation.Count -lt 1 -or
        $Manifest.train.Count+$Manifest.validation.Count -gt 65536) { throw 'Unsupported stream manifest or geometry' }
    $base = (Resolve-Path -LiteralPath $Directory -ErrorAction Stop).Path
    $names = @{}
    $trainHashes = @{}
    $identity = [Text.StringBuilder]::new("v1|byte257|$($Manifest.seed)|$Context|$Rows")
    $train = [Collections.Generic.List[object]]::new()
    foreach ($split in 'train','validation') {
        foreach ($shard in $Manifest.$split) {
            if ($names.ContainsKey($shard.name) -or $shard.sha256 -cnotmatch '^[0-9A-F]{64}$') { throw 'Duplicate name or bad digest' }
            $names[$shard.name] = $true
            if ($split -eq 'train') {
                $trainHashes[$shard.sha256] = $true
                $train.Add([pscustomobject]@{name=$shard.name;sha256=$shard.sha256})
            } elseif ($trainHashes.ContainsKey($shard.sha256)) { throw 'Training and validation overlap' }
            $null = Read-BloodShard $base $shard
            $null = $identity.Append("|$split|$($shard.name)|$($shard.sha256)")
        }
    }
    $digest = Get-BloodDigest ([Text.Encoding]::UTF8.GetBytes($identity.ToString()))
    $position = [ordered]@{identity=$digest;epoch=0;shard=0;offset=0}
    if ($null -ne $Cursor) {
        if ($Cursor.identity -cne $digest) { throw 'Cursor does not match dataset, tokenizer, seed or batch geometry' }
        foreach ($key in 'epoch','shard','offset') {
            if ("$($Cursor.$key)" -notmatch '^\d+$') { throw "Invalid cursor $key" }
            $position[$key] = [int]$Cursor.$key
        }
        if ($position.shard -ge $train.Count -or $position.offset%$Context -ne 0) { throw 'Invalid cursor position' }
    }
    $order = Get-BloodOrder $train.Count $Manifest.seed $position.epoch
    $current = Read-BloodShard $base $train[$order[$position.shard]]
    if ($position.offset -gt $current.Length) { throw 'Invalid cursor offset' }
    [pscustomobject]@{
        Directory=$base; Seed=[long]$Manifest.seed; Rows=$Rows; Context=$Context; Train=$train
        Cursor=[pscustomobject]$position; Pending=$null; Order=$order; Data=$current
    }
}

function Read-BloodBatch($Stream) {
    if ($null -ne $Stream.Pending) { throw 'Acknowledge or discard the outstanding batch first' }
    $cursor = $Stream.Cursor
    $shard = $Stream.Train[$Stream.Order[$cursor.shard]]
    if ($null -eq $Stream.Data) { $Stream.Data = Read-BloodShard $Stream.Directory $shard }
    $bytes = $Stream.Data
    $ctx = $Stream.Context
    $available = $bytes.Length+1-$cursor.offset
    $valid = [int][math]::Min($available,$ctx*$Stream.Rows)
    $rows = [int][math]::Ceiling($valid/$ctx)
    $windows = [int[]]::new($rows*($ctx+1))
    $mask = [int[]]::new($rows*$ctx)
    [Array]::Fill[int]($mask,1,0,$valid)
    for ($row=0;$row -lt $rows;$row++) {
        $at = $cursor.offset+$row*$ctx
        $dest = $row*($ctx+1)
        $length = [math]::Min($ctx,$bytes.Length+1-$at)
        if (!$at) { $windows[$dest]=256 } else { $windows[$dest]=$bytes[$at-1] }
        $copy = [math]::Min($length,$bytes.Length-$at)
        if ($copy) { [Array]::Copy($bytes,$at,$windows,$dest+1,$copy) }
        if ($length -gt $copy) { $windows[$dest+1+$copy]=256 }
    }
    $next = $cursor.PSObject.Copy()
    $next.offset += $valid
    if ($valid -eq $available) {
        $next.offset = 0
        $next.shard++
        if ($next.shard -eq $Stream.Train.Count) {
            $next.shard=0
            $next.epoch++
        }
    }
    $Stream.Pending = $next
    [pscustomobject]@{name=$shard.name;offset=$cursor.offset;capacity=$ctx*$Stream.Rows;targets=$valid;windows=$windows;mask=$mask}
}

function Complete-BloodBatch($Stream,[switch]$Discard) {
    if ($null -eq $Stream.Pending) { throw 'No outstanding batch' }
    if (!$Discard) {
        if ($Stream.Pending.epoch -ne $Stream.Cursor.epoch) {
            $Stream.Order = Get-BloodOrder $Stream.Train.Count $Stream.Seed $Stream.Pending.epoch
        }
        if (!$Stream.Pending.offset) { $Stream.Data=$null }
        $Stream.Cursor = $Stream.Pending
    }
    $Stream.Pending = $null
}

function Invoke-BloodPacket($Process,$Request) {
    if ($Process.HasExited) { throw "Worker exited $($Process.ExitCode)" }
    $Process.StandardInput.WriteLine(($Request | ConvertTo-Json -Compress -Depth 10))
    $reply = $Process.StandardOutput.ReadLineAsync().WaitAsync([timespan]::FromMinutes(3)).GetAwaiter().GetResult()
    if (!$reply) { throw 'Incomplete worker reply' }
    $data = $reply | ConvertFrom-Json
    if ($data.error) { throw "Worker rejected packet ($($data.error))" }
    $data
}

function Invoke-BloodBatch($Process,$Batch,[double]$Rate=0.002) {
    if ($Batch.targets -eq $Batch.capacity) {
        $result = Invoke-BloodPacket $Process @{op='step';windows=$Batch.windows;rate=$Rate}
    } else {
        $begin = Invoke-BloodPacket $Process @{op='begin';targets=$Batch.targets;rate=$Rate}
        if ($begin.step -isnot [long] -or $begin.step -lt 0 -or
            $begin.remaining -isnot [long] -or $begin.remaining -ne $Batch.targets) { throw 'Invalid begin reply' }
        $result = Invoke-BloodPacket $Process @{op='micro';windows=$Batch.windows;mask=$Batch.mask}
        if ($result.committed -isnot [bool] -or !$result.committed -or
            $result.remaining -isnot [long] -or $result.remaining -ne 0 -or
            $result.chunks -isnot [long] -or $result.chunks -ne 1 -or
            $result.step -ne $begin.step+1) { throw 'Incomplete update' }
    }
    # IsFinite alone coerces null and strings to numbers. Check JSON types before comparing.
    if ($result.targets -isnot [long] -or $result.targets -ne $Batch.targets -or
        $result.step -isnot [long] -or $result.step -le 0 -or
        ($result.loss -isnot [double] -and $result.loss -isnot [long]) -or
        ![double]::IsFinite($result.loss) -or $result.loss -lt 0) { throw 'Invalid batch reply' }
    $result
}
function Start-BloodStreamWorker {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]$Stream,
        [Parameter(Mandatory)][string]$Bin,
        [string]$Size='small', [int]$Seed=42, [int]$Workers=4,
        [switch]$Gpu, [string]$Resume, [string]$Cuda=$env:BLOODTORCH_CUDA
    )
    $device = if ($Gpu) { 'cuda' } else { 'cpu' }
    $start = [Diagnostics.ProcessStartInfo]::new((Resolve-Path -LiteralPath "$Bin/bloodtorch-$device.exe" -ErrorAction Stop).Path)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.StandardInputEncoding = [Text.UTF8Encoding]::new($false,$true)
    $start.StandardOutputEncoding = [Text.UTF8Encoding]::new($false,$true)
    if ($Gpu) {
        if (!$Cuda) { $Cuda = "$Bin/../.tools/cu13" }
        $start.Environment['PATH']="$Cuda\bin\x86_64;$Cuda\bin;$env:Path"
        $start.Environment['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
        $start.Environment['CUDA_VISIBLE_DEVICES']='0'
    }
    $open = @{size=$Size;docs=@();rows=$Stream.Rows;context=$Stream.Context;accumulate=$true;workers=$Workers;seed=$Seed}
    $step = 0
    if ($Resume) {
        $pair = Get-Content -Raw -LiteralPath "$Resume.json" -ErrorAction Stop | ConvertFrom-Json
        if ($pair.model_sha256 -cne (Get-FileHash -LiteralPath $Resume -ErrorAction Stop).Hash -or
            $pair.cursor.identity -cne $Stream.Cursor.identity -or $pair.cursor.offset -ne $Stream.Cursor.offset -or
            $pair.cursor.epoch -ne $Stream.Cursor.epoch -or $pair.cursor.shard -ne $Stream.Cursor.shard) {
            throw 'Checkpoint and cursor mismatch'
        }
        $open.base=(Resolve-Path -LiteralPath $Resume).Path
        $open.resume=$true
        $step=$pair.step
    } elseif ($Stream.Cursor.epoch -or $Stream.Cursor.shard -or $Stream.Cursor.offset) {
        throw 'A noninitial stream cursor needs a matching checkpoint'
    }
    $proc = [Diagnostics.Process]::Start($start)
    try {
        $intro = Invoke-BloodPacket $proc $open
        if ($intro.vocab -ne 257 -or $intro.step -ne $step -or $intro.rows -ne $Stream.Rows -or
            $intro.config.context -ne $Stream.Context -or ($intro.device -eq 'cpu') -eq [bool]$Gpu) {
            throw 'Stream worker configuration mismatch'
        }
        return $proc
    } catch {
        if (!$proc.HasExited) { $proc.Kill($true) }
        $proc.Dispose()
        throw
    }
}

function Stop-BloodStreamWorker($Process) {
    try {
        if (!$Process.HasExited) { $Process.StandardInput.WriteLine('quit') }
        if (!$Process.WaitForExit(15000) -or $Process.ExitCode) { throw 'Stream worker failed to exit normally' }
    } finally {
        if (!$Process.HasExited) { $Process.Kill($true) }
        $Process.Dispose()
    }
}

function Save-BloodStream($Process,$Stream,[string]$Path) {
    if ($null -ne $Stream.Pending) { throw 'Cannot save while a batch is outstanding' }
    $dest = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
    if ([IO.File]::Exists($dest) -or [IO.File]::Exists("$dest.json")) { throw 'Choose a fresh checkpoint pair' }
    $saved = Invoke-BloodPacket $Process @{op='save';path=$dest;resume=$true;versioned=$true}
    $pair = [ordered]@{cursor=$Stream.Cursor;step=$saved.step;model_sha256=(Get-FileHash -LiteralPath $dest -ErrorAction Stop).Hash}
    $temp = "$dest.$([guid]::NewGuid()).tmp"
    [IO.File]::WriteAllText($temp,($pair | ConvertTo-Json -Depth 4))
    [IO.File]::Move($temp,"$dest.json")
    $pair
}
