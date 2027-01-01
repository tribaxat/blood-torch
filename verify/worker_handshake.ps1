#Requires -Version 7.4
# Checks the extra fields of the opening reply (#145). Build runtime/build.ps1 first, with -Gpu for -Gpu.
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false # test deliberate failures below
$root = Split-Path -Parent $PSScriptRoot
$device = if ($Gpu) { 'cuda' } else { 'cpu' }
$worker = "$root/runs/bloodtorch-$device.exe"
$old = $env:Path
if ($Gpu) {
    $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
    $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
}
# Returns the raw reply lines. A fatal request must be last and its message is returned too.
function Invoke-Session([object[]]$Requests) {
    $lines = foreach ($r in $Requests) { ConvertTo-Json -InputObject $r -Depth 12 -Compress }
    $stderr = "$root/runs/$([guid]::NewGuid()).stderr"
    try {
        $out = @((@($lines)+'quit') | & $worker 2> $stderr)
        [pscustomobject]@{ Lines = $out; Code = $LASTEXITCODE; Message = (Get-Content -LiteralPath $stderr -Raw) }
    } finally { if (Test-Path -LiteralPath $stderr) { Remove-Item -LiteralPath $stderr } }
}
function Read-Constant([string]$Path, [string]$Name) {
    $m = [regex]::Match([IO.File]::ReadAllText("$root/$Path"), "(?m)^const $Name\s*:\s*\w+\s*=\s*(\d+)\s*$")
    if (!$m.Success) { throw "No constant $Name in $Path" }
    [uint64]$m.Groups[1].Value
}
# The cap is derived from the parameter ceiling: four FP32 vectors, the merge table, a 52-byte header and two counters.
function Test-SnapshotRule { if (![regex]::IsMatch([IO.File]::ReadAllText("$root/runtime/worker.blood"), "(?m)^const MAX_SNAPSHOT\s*:\s*u64\s*=\s*16\*MAX_PARAMS\+68\+8\*MAX_MERGES\s*$")) { throw "MAX_SNAPSHOT is not 16*MAX_PARAMS+68+8*MAX_MERGES" } }
# The rule in runtime/README.md: a worker without these fields is older. Ignore the reply otherwise.
function Test-Handshake($Reply) { $null -ne $Reply.worker_version -and $null -ne $Reply.protocol -and $null -ne $Reply.limits }

try {
    $open = @{size='1x32';docs=@('A small blue bird. '*64);seed=42}
    $s = Invoke-Session @($open,@{op='step'})
    if ($s.Code -or $s.Lines.Count -ne 2) { throw "Session failed: $($s.Code) $($s.Message)" }
    $raw = $s.Lines[0]
    $reply = ConvertFrom-Json $raw

    # Existing fields keep their names and order. Compare keys, not just a parsed object.
    $legacy = 'device','dtype','storage','loss_scale','params','width','vocab','memory','step','rows','targets','config','starts'
    $added = 'worker_version','protocol','limits','device_info','recompute','requested'
    $keys = @($reply.PSObject.Properties.Name)
    if (($keys -join ',') -ne (($legacy+$added) -join ',')) { throw "Unexpected keys $($keys -join ',')" }
    # A client written against the old reply reads only the old prefix. The text up to starts is unchanged.
    $prefix = [regex]::Match($raw,'^(.*"starts":\[[0-9,]*\]),"worker_version"')
    if (!$prefix.Success) { throw 'Old fields are not a text prefix of the reply' }
    $oldReply = ConvertFrom-Json "$($prefix.Groups[1].Value)}"
    if ($oldReply.device -ne $reply.device -or $oldReply.params -ne 20992 -or $oldReply.config.params -ne 20992 -or $oldReply.starts[-1] -ne $reply.starts[-1]) {
        throw 'Old client read different values'
    }
    $step = ConvertFrom-Json $s.Lines[1]
    if ($step.step -ne 1 -or ![double]::IsFinite($step.loss)) { throw 'Step after the extended reply failed' }
    if (!(Test-Handshake $reply) -or (Test-Handshake $oldReply)) { throw 'Absence rule does not tell the replies apart' }
    Write-Output "Old fields keep name, order and values ($($legacy.Count) fields); absence of $($added[0..2] -join ', ') marks an older worker"

    # Version and protocol.
    $version = [regex]::Match([IO.File]::ReadAllText("$root/package.blood"),'version:\s*"([^"]+)"').Groups[1].Value
    if ($reply.worker_version -cne $version) { throw "worker_version $($reply.worker_version) differs from package $version" }
    if ($reply.protocol -isnot [int] -and $reply.protocol -isnot [long] -or $reply.protocol -lt 1) { throw "Bad protocol $($reply.protocol)" }

    # Each limit equals the constant that the planner and the open path use, read from source.
    $maxVocab = Read-Constant 'gpt.blood' 'MAX_VOCAB'
    $maxMerges = $maxVocab-257
    $expected = [ordered]@{
        max_params = Read-Constant 'gpt.blood' 'MAX_PARAMS'
        max_context = Read-Constant 'gpt.blood' 'MAX_CONTEXT'
        max_vocab = $maxVocab
        snapshot_budget = Read-Constant 'runtime/worker.blood' 'DEFAULT_SNAPSHOT_BUDGET'
        snapshot_max = 16*(Read-Constant 'gpt.blood' 'MAX_PARAMS')+68+8*$maxMerges
    }
    if (($reply.limits.PSObject.Properties.Name -join ',') -ne ($expected.Keys -join ',')) { throw 'Unexpected limit names' }
    foreach ($name in $expected.Keys) {
        if ([uint64]$reply.limits.$name -ne $expected[$name]) { throw "limit $name is $($reply.limits.$name), source says $($expected[$name])" }
    }
    Test-SnapshotRule
    $lim = $reply.limits
    # The snapshot budget follows the request, and never exceeds the hard cap.
    $small = (ConvertFrom-Json (Invoke-Session @($open + @{snapshot_budget_bytes=1000}) ).Lines[0]).limits.snapshot_budget
    $huge = (ConvertFrom-Json (Invoke-Session @($open + @{snapshot_budget_bytes=4611686018427387904}) ).Lines[0]).limits.snapshot_budget
    if ($small -ne 1000 -or [uint64]$huge -ne $lim.snapshot_max) { throw "Snapshot budget $small, $huge" }
    Write-Output "Limits equal the source constants: $((ConvertTo-Json $lim -Compress))"

    # Requests beyond a reported limit are refused as before. Probe from the reported numbers.
    $r = Invoke-Session @($open + @{context=[int]$lim.max_context})
    if ($r.Code -or (ConvertFrom-Json $r.Lines[0]).config.context -ne $lim.max_context) { throw 'Maximum context refused' }
    $r = Invoke-Session @($open + @{context=[int]$lim.max_context+32})
    if ($r.Code -ne 1 -or $r.Message -notlike '*blood failure: std.Malformed*' -or $r.Lines.Count -ne 1 -or (ConvertFrom-Json $r.Lines[0]).error -cne 'open_failed') { throw "Context above the limit: $($r.Code) $($r.Message)" }
    # Width 1024, vocabulary 257: the smallest depth over the parameter limit.
    $fixed = 1024*(257+2)
    $layers = [int][math]::Floor(($lim.max_params-$fixed)/(12*1024*1024+13*1024))+1
    $r = Invoke-Session @(@{size="${layers}x1024";docs=@('A');seed=1})
    if ($r.Code -ne 1 -or $r.Message -notlike '*blood failure: std.Malformed*' -or $r.Lines.Count -ne 1 -or (ConvertFrom-Json $r.Lines[0]).error -cne 'open_failed') { throw "Model above the limit: $($r.Code) $($r.Message)" }
    Write-Output "Context $($lim.max_context) opens, $($lim.max_context+32) and ${layers}x1024 are refused"

    # The device.
    $info = $reply.device_info
    if ($Gpu) {
        if ($info.kind -ne 'cuda' -or $info.name -ne $reply.device -or [string]::IsNullOrEmpty($info.name) -or
            $info.total_bytes -le 0 -or $info.free_bytes -le 0 -or $info.free_bytes -gt $info.total_bytes) {
            throw "Bad CUDA device_info $(ConvertTo-Json $info -Compress)"
        }
        $smi = (& nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | Select-Object -First 1)
        if ($LASTEXITCODE -eq 0 -and [math]::Abs([double]$smi*1MB-[double]$info.total_bytes) -gt 256MB) { throw "Total $($info.total_bytes) disagrees with nvidia-smi $smi MiB" }
    } elseif (($info.PSObject.Properties.Name -join ',') -ne 'kind' -or $info.kind -ne 'cpu') {
        throw "Bad CPU device_info $(ConvertTo-Json $info -Compress)"
    }
    Write-Output "device_info $(ConvertTo-Json $info -Compress)"
} finally {
    $env:Path = $old
}

# Leave no exit code of a refused probe behind for the CI shell.
exit 0
