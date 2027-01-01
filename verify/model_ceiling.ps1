#Requires -Version 7.4
# Model ceiling of 1,400,000,000 parameters (issue 133). CPU part: the planner tests and the CPU `plan` of the three
# candidate shapes, the boundary of the ceiling and the unchanged plan below the former ceiling. It needs the root build
# (`build.ps1`) and runs in the CPU workflow. With -Gpu: builds the graphs of the candidates device-free and compares plan with
# allocation, opens a downscaled accumulating recompute graph on the GPU and compares its allocation with the plan, and
# checks that the CUDA worker refuses a plan that does not fit before it builds any host state. Run the GPU part alone
# under the shared GPU lock. Needs `gpu/build.ps1` and `runtime/build.ps1 -Gpu` outputs (it rebuilds the first).
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/model-ceiling-$([guid]::NewGuid().ToString('N'))").FullName
Write-Host "Reports in runs/$(Split-Path $dir -Leaf)"

# Each named planner test must execute once and pass. build.ps1 runs them too.
. "$root/scripts/windows.ps1"
$old = $env:Path, $env:BLOOD_CC, $env:LIB, $env:BLOOD_NO_VERDICT_CACHE
$text = ''
$names = 'the parameter ceiling is 1,400,000,000', 'the former 150,000,000 ceiling no longer refuses',
    '24x2048 at vocabulary 32,768 plans with recompute', 'a device plan fits only at its exact size',
    'the batch cap bounds rows, context and vocabulary', 'plan accepts the largest attention scores',
    'plan accepts 2^32-65536 logit elements', 'plan sizes workspaces above 2^32 bytes', 'CUDA plans straddling 2^32 workspace bytes'
try {
    $env:Path = "$root\.tools\llvm\bin;$env:Path"
    $env:BLOOD_CC = "$root\.tools\llvm\bin\clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    $env:BLOOD_NO_VERDICT_CACHE = '1'
    Push-Location $root
    foreach ($name in $names) {
        $one = & "$root/.tools/bin/blood.exe" test -k $name 2>&1 | Out-String
        $code = $LASTEXITCODE
        $text += $one
        if ($code -or $one -notmatch 'executed=1 passed=1 failed=0') { throw "Planner test failed or did not run: $name" }
    }
    Pop-Location
} finally { $env:Path, $env:BLOOD_CC, $env:LIB, $env:BLOOD_NO_VERDICT_CACHE = $old }
Set-Content "$dir/planner-tests.txt" $text
Write-Host "planner tests: $($names.Count) executed, $($names.Count) passed"

# The CPU plan of the candidates: parameter counts and the default (no recompute) plan of 1,024 targets at vocabulary 32,768.
$cli = "$root/bloodtorch.exe"
function Get-Plan([string[]]$PlanArgs) {
    $out = & $cli plan @PlanArgs 2>&1 | Out-String
    [pscustomobject]@{ Code = $LASTEXITCODE; Text = $out }
}
foreach ($c in @(@('24x2048',1275711488),@('20x2240',1278211200),@('32x1792',1292594688))) {
    $r = Get-Plan @($c[0],'2','512','32768','1')
    if ($r.Code) { throw "CPU plan refused $($c[0]): $($r.Text)" }
    $j = $r.Text | ConvertFrom-Json
    if ($j.config.params -ne $c[1] -or $j.plan.parameters -ne 4*$c[1] -or !$j.plan.cuda.supported -or $j.plan.cuda.gradient -ne 4*$c[1]) {
        throw "Plan of $($c[0]) differs: $($r.Text)"
    }
    Write-Host "$($c[0]) params=$($c[1]) device_total=$($j.plan.cuda.device_total)"
}
# A valid control at the ceiling (1,400,000,000 exactly) and a single counterexample one vocabulary row above it.
$at = Get-Plan @('35x1792','2','512','28153','1')
if ($at.Code -or ($at.Text | ConvertFrom-Json).config.params -ne 1400000000) { throw "Plan at the ceiling: $($at.Text)" }
$over = Get-Plan @('35x1792','2','512','28154','1')
if (!$over.Code -or $over.Text -match '"plan"') { throw "Plan above the ceiling was accepted: $($over.Text)" }
# Below the former ceiling the plan is byte-identical to the one v0.6.2 printed (one line).
$golden = '{"config":{"layers":17,"width":800,"heads":25,"head_width":32,"mlp":3200,"vocab":24076,"context":128,"position":"rotary","memory":false,"params":149999200},"plan":{"dtype":"fp32","unit":"bytes","rows":4,"context":128,"targets":512,"parameters":599996800,"optimizer":1199993600,"persistent":1799990400,"cpu":{"groups":4,"gradient":2999984000,"activations":471996416,"attention":117964800,"logits":49307648,"teacher":0,"estimated_peak":5439251456},"cuda":{"supported":true,"gradient":599996800,"activations":1120665600,"attention":222822400,"logits":98615296,"scratch":40192,"workspace":3842130688,"teacher":0,"device_total":3842130688,"host_staging":47144,"host_total":1800037544}}}'
$below = Get-Plan @('17x800','4','128','24076','4')
if ($below.Code -or $below.Text.Trim() -cne $golden) { throw "Plan below the former ceiling differs from v0.6.2: $($below.Text)" }
# Just above the former ceiling is accepted now.
$above = Get-Plan @('17x800','4','128','24078','4')
if ($above.Code -or ($above.Text | ConvertFrom-Json).config.params -ne 150000800) { throw "Plan above the former ceiling: $($above.Text)" }
Set-Content "$dir/cpu-plans.txt" "$($at.Text)$($below.Text)$($above.Text)"
Write-Host 'cpu plans ok'
if (!$Gpu) { return }

& pwsh -NoProfile -File "$root/gpu/build.ps1"
if ($LASTEXITCODE) { throw 'GPU build failed' }
function Invoke-Gpu([string[]]$GpuArgs) {
    $out = & pwsh -NoProfile -File "$root/gpu/run.ps1" @GpuArgs 2>&1 | Out-String
    if ($LASTEXITCODE) { throw "gpu $($GpuArgs -join ' ') failed: $out" }
    $out
}
# Device-free, at the full shape: the graph builder asserts plan == allocation, and the output repeats both sizes.
$log = ''
foreach ($shape in @(@('24x2048','2','512'),@('20x2240','2','512'),@('32x1792','2','512'),@('24x2048','1','1024'))) {
    $out = Invoke-Gpu (@('ceiling-plan',$shape[0],'32768',$shape[1],$shape[2],'24'))
    $log += $out
    $lines = @($out -split "`r?`n" | Where-Object { $_ })
    if ($lines.Count -ne 2) { throw "Expected two plans for $($shape -join ' '): $out" }
    foreach ($l in $lines) {
        if ($l -notmatch 'recompute=(\w+) plan_bytes=(\d+) allocation_bytes=(\d+) .* shortfall=(\d+) error=(.*)$' -or $Matches[2] -ne $Matches[3]) { throw "Plan differs from allocation: $l" }
        $kept = $Matches[1] -eq 'true'
        if ($kept -and ($Matches[4] -ne '0' -or $Matches[5])) { throw "Recompute plan does not fit 24 GiB: $l" }
        if (!$kept -and ([long]$Matches[4] -le 0 -or $Matches[5] -notmatch "short by $($Matches[4]) bytes")) { throw "Plan without recompute was not refused with its shortfall: $l" }
    }
}
Set-Content "$dir/full-shape-plans.txt" $log
Write-Host 'full-shape plans equal their allocation; without recompute each is refused on 24 GiB with its shortfall'

$smi = nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
if ($LASTEXITCODE) { throw 'Missing GPU' }
Set-Content "$dir/gpu.txt" $smi
Write-Host "gpu: $smi"
# Downscaled graphs on the device: accumulating with recompute, allocation against plan.
$log = ''
foreach ($shape in @(@('4x128','257','16','128'),@('8x256','1024','8','256'),@('2x512','257','2','512'))) {
    $out = Invoke-Gpu (@('ceiling-open') + $shape)
    $log += $out
    if ($out -notmatch 'plan_bytes=(\d+) allocation_bytes=(\d+) ceiling_open_ok=True' -or $Matches[1] -ne $Matches[2]) { throw "Downscaled allocation differs from plan: $out" }
    Write-Host $out.Trim()
}
Set-Content "$dir/downscaled-open.txt" $log

# The CUDA worker refuses a plan that does not fit, with the shortfall on stderr, one open_failed reply and exit 1.
$worker = "$root/runs/bloodtorch-cuda.exe"
$cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
$env:Path = "$cuda\bin\x86_64;$cuda\bin;$env:Path"
function Invoke-Refusal([hashtable]$Open) {
    $err = "$dir/$([guid]::NewGuid().ToString('N')).stderr"
    $line = $Open | ConvertTo-Json -Compress
    $replies = @($line,'quit' | & $worker 2> $err); $code = $LASTEXITCODE
    $message = Get-Content -LiteralPath $err -Raw
    [pscustomobject]@{ Code = $code; Replies = $replies; Message = $message }
}
$base = @{ size = '24x2048'; docs = @(); rows = 2; context = 512; workers = 1; accumulate = $true }
# Against an explicit budget: the plan without recompute needs 35,209,036,544 device bytes at vocabulary 257 or more.
$r = Invoke-Refusal ($base + @{ device_budget_bytes = 1000000000 })
if ($r.Code -ne 1 -or $r.Replies.Count -ne 1 -or $r.Replies[0] -cne '{"error":"open_failed"}' -or $r.Message -notmatch 'limit is 1000000000, short by \d+ bytes') {
    throw "Budget refusal: exit $($r.Code), replies '$($r.Replies)', stderr '$($r.Message)'"
}
# Against the free memory of the device, with no budget given. Only where the whole plan cannot fit the card.
$total = [long](($smi -split ',')[2] -replace '[^\d]','')
if ($total -lt 30000) {
    $r = Invoke-Refusal $base
    if ($r.Code -ne 1 -or $r.Replies.Count -ne 1 -or $r.Replies[0] -cne '{"error":"open_failed"}' -or $r.Message -notmatch 'short by \d+ bytes') {
        throw "Free-memory refusal: exit $($r.Code), replies '$($r.Replies)', stderr '$($r.Message)'"
    }
    Write-Host "worker refused the plan without recompute: $($r.Message.Trim())"
} else { Write-Host "free-memory refusal skipped: the device has $total MiB" }
Write-Host 'model ceiling ok'
