#Requires -Version 7.4
# Checks the optional `device` of the opening request (#54): the opening reply shows the request and the device
# that runs the job, and an unavailable or malformed device is refused before anything else is opened.
# Build runtime/build.ps1 first, with -Gpu for -Gpu (run that part alone, with the gpu lock held).
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false # test deliberate failures below
$root = Split-Path -Parent $PSScriptRoot
$kind = if ($Gpu) { 'cuda' } else { 'cpu' }
$worker = "$root/runs/bloodtorch-$kind.exe"
$old = $env:Path
if ($Gpu) {
    $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
    $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
}
function Invoke-Session([object[]]$Requests) {
    $lines = foreach ($r in $Requests) { ConvertTo-Json -InputObject $r -Depth 12 -Compress }
    $stderr = "$root/runs/$([guid]::NewGuid()).stderr"
    try {
        $out = @((@($lines)+'quit') | & $worker 2> $stderr)
        [pscustomobject]@{ Lines = $out; Code = $LASTEXITCODE; Message = (Get-Content -LiteralPath $stderr -Raw) }
    } finally { if (Test-Path -LiteralPath $stderr) { Remove-Item -LiteralPath $stderr } }
}
$dir = (New-Item -ItemType Directory "$root/runs/worker-device-$([guid]::NewGuid())").FullName
try {
    $open = @{size='1x32';docs=@('A small blue bird. '*64);seed=42}
    $step = @{op='step';rate=0.002}
    $save = @{op='save';resume=$true;versioned=$true;path="$dir/control.btr"}

    # Served requests: the reply names the request and the device that ran the job. A refusal of the
    # others is checked below. The served request changes nothing else: the step matches the default.
    $bound = 0
    $served = if ($Gpu) { @('cuda','cuda:0') } else { @('auto','cpu') }
    $control = Invoke-Session @($open,$step)
    if ($control.Code) { throw "Control failed: $($control.Code) $($control.Message)" }
    $c0 = ConvertFrom-Json $control.Lines[0]
    if ($c0.requested -cne 'default' -or $c0.device_info.kind -ne $kind) { throw "Default reply: $($control.Lines[0])" }
    foreach ($name in $served) {
        $s = Invoke-Session @(($open + @{device=$name}),$step)
        if ($s.Code -or $s.Lines.Count -ne 2) { throw "Device $name refused: $($s.Code) $($s.Message)" }
        $r = ConvertFrom-Json $s.Lines[0]
        if ($r.requested -cne $name -or $r.device_info.kind -ne $kind -or $r.device -cne $c0.device) { throw "Reply for ${name}: $($s.Lines[0])" }
        $a = ConvertFrom-Json $s.Lines[1]; $b = ConvertFrom-Json $control.Lines[1]
        # CUDA sums vary in the last digits between identical runs, so it gets a bound on the loss.
        $bound = if ($Gpu) { 1e-4*[math]::Abs($b.loss) } else { 0 }
        if ([math]::Abs($a.loss-$b.loss) -gt $bound -or $a.step -ne $b.step) { throw "Device $name changed the step" }
    }
    Write-Output "Served: $($served -join ', ') run on $kind, reply requested and device_info say so, step equals the default (within 1e-4 on CUDA)"

    # Refused requests: open_failed once, exit 1, a message naming the reason, and nothing opened or
    # created. The budget and base probes would each give another message if the device were checked later.
    $refused = @(
        @{device=if ($Gpu) {'auto'} else {'cuda'};text='unavailable'}
        @{device=if ($Gpu) {'cpu'} else {'cuda:0'};text='unavailable'}
        @{device='cuda:1';text='unavailable'}
        @{device='cuda:4294967296';text='unavailable'}
        @{device='gpu';text='Use device'}
        @{device='';text='Use device'}
        @{device='cuda:';text='Use device'}
        @{device='CUDA';text='Use device'}
        @{device=7;text='blood failure'}
    )
    $before = @(Get-ChildItem $dir).Count
    foreach ($case in $refused) {
        $probe = $open + @{device=$case.device;host_budget_bytes=1;base="$dir/missing.btr"}
        $r = Invoke-Session @($probe,$step)
        if ($r.Code -ne 1 -or $r.Lines.Count -ne 1 -or (ConvertFrom-Json $r.Lines[0]).error -cne 'open_failed' -or $r.Message -notlike "*$($case.text)*" -or
            $r.Message -like '*Insufficient*' -or $r.Message -like '*missing*') {
            throw "Device '$($case.device)': $($r.Code) $($r.Lines -join '|') $($r.Message)"
        }
    }
    if (@(Get-ChildItem $dir).Count -ne $before) { throw 'A refusal created a file' }
    # The next session is the same as before the refusals.
    $again = Invoke-Session @($open,$step)
    if ($again.Code -or [math]::Abs((ConvertFrom-Json $again.Lines[1]).loss-(ConvertFrom-Json $control.Lines[1]).loss) -gt $bound) { throw 'A session after the refusals differs from the control' }
    Write-Output "Refused $($refused.Count) devices with open_failed, a named reason and no file; the next session matched the control"
} finally {
    $env:Path = $old
    Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
}
exit 0
