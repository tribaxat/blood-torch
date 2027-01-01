#Requires -Version 7.4
# Recompute mode: the CPU worker refuses it with open_failed, the CUDA worker plans and trains with it.
# Run runtime/build.ps1 first, and runtime/build.ps1 -Gpu plus gpu/build.ps1 for -Gpu.
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
$cpu = "$root/runs/bloodtorch-cpu.exe"
$worker = "$root/runs/bloodtorch-cuda.exe"
function Invoke-Session([string]$Exe,[object[]]$Queries) {
    $lines = $Queries | ForEach-Object { ConvertTo-Json -Compress -InputObject $_ }
    $out = @((@($lines)+'quit') | & $Exe | ConvertFrom-Json)
    if ($LASTEXITCODE -or $out.Count -ne $Queries.Count) { throw 'Incomplete recompute session' }
    $out
}

# A valid control opens and reports recompute off. The refusal is the #146 opening refusal: one open_failed reply and nothing else
# on the reply stream, the reason on standard error, exit 1. A second session then opens as usual.
$control = Invoke-Session $cpu @(@{size='1x32';docs=@();recompute=$false})
if ($control[0].recompute -ne $false) { throw 'CPU control did not report recompute false' }
$open = @{size='1x32';docs=@();recompute=$true} | ConvertTo-Json -Compress
$err = "$root/runs/$([guid]::NewGuid()).stderr"
try {
    $replies = @($open,'quit' | & $cpu 2> $err); $code = $LASTEXITCODE
    $message = Get-Content -LiteralPath $err -Raw
} finally { Remove-Item -LiteralPath $err -ErrorAction SilentlyContinue }
if ($code -ne 1 -or $replies.Count -ne 1 -or $replies[0] -cne '{"error":"open_failed"}' -or $message -notlike '*recompute requires the CUDA worker*') {
    throw "CPU worker refusal is not open_failed with exit 1: exit $code, replies '$replies', stderr '$message'"
}
$after = Invoke-Session $cpu @(@{size='1x32';docs=@();recompute=$false})
if ($after[0].recompute -ne $false -or $after[0].device -ne 'cpu') { throw 'Session after the refusal did not open' }
Write-Output 'cpu control=opened recompute=refused with open_failed and exit 1, next session opened'
if (!$Gpu) { return }

$old = $env:Path
try {
    $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
    $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
    # Hidden-width buffers: 4 + 40 per layer, or 4 + layers + 39 with recompute. Contexts 128, 256 and 512 use
    # square attention, whose score and derivative matrices are per layer, or shared with recompute.
    function Get-Activations([int]$Layers,[int]$Width,[int]$Targets,[bool]$Recompute) {
        $x = $Targets*$Width*4
        $count = if ($Recompute) { 4+$Layers+39 } else { 4+40*$Layers }
        $count*$x
    }
    foreach ($shape in @(@{size='4x128';layers=4;width=128;rows=16;context=128},
                         @{size='8x256';layers=8;width=256;rows=8;context=256})) {
        $targets = $shape.rows*$shape.context
        $docs = @('A blue kite over the hill. Mia picks it up. '*40)
        $base = @{size=$shape.size;seed=42;docs=$docs;rows=$shape.rows;context=$shape.context;workers=1}
        $on = $base.Clone()
        $on.recompute = $true
        $next = @{op='step';rate=0.002}
        $plain = Invoke-Session $worker @($base,@{op='plan'},$next,$next,@{op='context';context=$shape.context})
        $kept = Invoke-Session $worker @($on,@{op='plan'},$next,$next,@{op='context';context=$shape.context})
        if ($plain[0].recompute -ne $false -or $kept[0].recompute -ne $true) { throw "Opening reply recompute flag for $($shape.size)" }
        $a = Get-Activations $shape.layers $shape.width $targets $false
        $b = Get-Activations $shape.layers $shape.width $targets $true
        $s = $targets*($shape.width/32)*$shape.context*4
        $drop = $plain[1].cuda.workspace-$kept[1].cuda.workspace
        if ($plain[1].cuda.activations -ne $a -or $kept[1].cuda.activations -ne $b -or $drop -ne ($a-$b+2*($shape.layers-1)*$s) -or
            $plain[1].cuda.attention -ne 2*$shape.layers*$s -or $kept[1].cuda.attention -ne 2*$s) { throw "Plan mismatch for $($shape.size)" }
        $first = [math]::Abs($plain[2].loss-$kept[2].loss)
        $second = [math]::Abs($plain[3].loss-$kept[3].loss)
        if ($first -ge 0.0001 -or $second -ge 0.0001 -or $kept[3].step -ne 2 -or $kept[4] -ne $shape.context) {
            throw "Recompute differs from plain for $($shape.size): $first $second"
        }
        Write-Output "$($shape.size) rows=$($shape.rows) context=$($shape.context) activations=$a->$b loss=$($kept[2].loss) next=$($kept[3].loss) diff=$first,$second"
        & "$root/gpu/run.ps1" check-recompute $shape.size $shape.rows $shape.context
    }
    # Learned memory and accumulation go through the same graph. Each must plan, assert and match the plain run.
    $text = @('A blue kite over the hill. Mia picks it up. '*40)
    $window = @(0..128 | ForEach-Object { 65+($_ % 20) })
    $variants = @(
        @{name='memory';open=@{memory=$true};steps=@(@{op='step';rate=0.002},@{op='step';rate=0.002});loss=2},
        @{name='accumulate';open=@{accumulate=$true};steps=@(@{op='begin';targets=128;rate=0.002},@{op='micro';windows=$window});loss=3})
    foreach ($v in $variants) {
        $base = @{size='4x128';seed=42;docs=$text;rows=1;context=128;workers=1} + $v.open
        $on = $base.Clone()
        $on.recompute = $true
        $plain = Invoke-Session $worker (@($base,@{op='plan'})+$v.steps)
        $kept = Invoke-Session $worker (@($on,@{op='plan'})+$v.steps)
        $diff = [math]::Abs($plain[$v.loss].loss-$kept[$v.loss].loss)
        if ($kept[0].recompute -ne $true -or $kept[1].cuda.workspace -ge $plain[1].cuda.workspace -or $diff -ge 0.0001) {
            throw "Recompute with $($v.name): $diff"
        }
        Write-Output "$($v.name) 4x128 workspace=$($plain[1].cuda.workspace)->$($kept[1].cuda.workspace) loss=$($plain[$v.loss].loss) recompute=$($kept[$v.loss].loss)"
    }
    # 24 layers of width 512 at 1,024 targets: the case in docs/memory.md.
    & "$root/gpu/run.ps1" check-recompute 24x512 2 512
    # Tensor Core products run again in the replay: 12 per layer become 16.
    $mixed = @{size='4x128';seed=42;docs=@('A blue kite over the hill. Mia picks it up. '*40);rows=16;context=128;workers=1;dtype='bf16'}
    $reference = Invoke-Session $worker @($mixed,$next)
    $mixed.recompute = $true
    $replayed = Invoke-Session $worker @($mixed,$next)
    if ($reference[1].mma_products -ne 48 -or $replayed[1].mma_products -ne 64 -or
        [math]::Abs($reference[1].loss-$replayed[1].loss) -ge 0.003) { throw 'bf16 recompute products or loss' }
    Write-Output "bf16 4x128 mma=$($reference[1].mma_products)->$($replayed[1].mma_products) loss=$($reference[1].loss) recompute=$($replayed[1].loss)"
    # Tiled attention shares its tiles already. Recompute must still match.
    & "$root/gpu/run.ps1" check-recompute 4x64 1 1024
} finally { $env:Path = $old }
