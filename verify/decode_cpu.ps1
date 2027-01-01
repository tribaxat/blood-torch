#Requires -Version 7.4
# Greedy `generate` on the CPU worker, which decodes with a key and value cache, must match an
# uncached oracle: the `logits` request run on the same window for every token. The prompt plus
# generated tokens pass the context, so the window slides and the cache is rebuilt. The check
# repeats after weight changes and after a restore. -Reference names a worker built before the
# cache existed. Both then answer the same seeded sampling requests and must reply identically.
# Local check, not in CI (the library tests in cpu_decode_tests run there). It needs only
# runs/bloodtorch-cpu.exe (runtime/build.ps1).
param([string]$Worker = "$PSScriptRoot/../runs/bloodtorch-cpu.exe", [string]$Reference = '')
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot

function Start-Worker([string]$Exe) {
    $info = [Diagnostics.ProcessStartInfo]::new((Resolve-Path $Exe).Path)
    $info.RedirectStandardInput = $true
    $info.RedirectStandardOutput = $true
    $info.UseShellExecute = $false
    [Diagnostics.Process]::Start($info)
}
function Send($p, [hashtable]$Request) {
    $p.StandardInput.WriteLine((ConvertTo-Json -InputObject $Request -Depth 12 -Compress))
    $p.StandardInput.Flush()
    $line = $p.StandardOutput.ReadLine()
    if ($null -eq $line) { throw "Worker closed on $($Request.op)" }
    $reply = ConvertFrom-Json -InputObject $line
    if ($reply.error) { throw "Worker refused $($Request.op): $($reply.error)" }
    $reply
}
function Stop-Worker($p) {
    try { $p.StandardInput.WriteLine('quit'); $p.StandardInput.Flush() } catch {}
    if (!$p.WaitForExit(20000)) { $p.Kill() }
}
function Read-Uncached($p, [string]$Prompt, [int]$Length, [int]$Context) {
    $ids = [Collections.Generic.List[int]]::new()
    $ids.Add(256)
    foreach ($b in [Text.Encoding]::UTF8.GetBytes($Prompt)) { $ids.Add($b) }
    $first = $ids.Count
    for ($i = 0; $i -lt $Length; $i++) {
        $n = [math]::Min($Context, $ids.Count)
        $logits = (Send $p @{op='logits';ids=@($ids.GetRange($ids.Count-$n,$n))}).logits
        $best = 0
        for ($j = 1; $j -lt $logits.Count; $j++) { if ($logits[$j] -gt $logits[$best]) { $best = $j } }
        if ($best -eq 256) { break }
        $ids.Add($best)
    }
    [Text.Encoding]::UTF8.GetString([byte[]]@($ids.GetRange($first,$ids.Count-$first)))
}

$context = 128
$doc = ('The blue kite rose over the hill. ' * 5).Substring(0, $context-1)
$window = @(256) + @([Text.Encoding]::ASCII.GetBytes($doc)) + @(256)
$open = @{size='2x64';seed=7;docs=@();context=$context;rows=1;workers=1}
$prompt = 'The kite'
$length = 200
$greedy = @{op='generate';prompt=$prompt;length=$length;temperature=0}
$file = "$root/runs/decode-cpu-$([guid]::NewGuid()).btr"
$seen = @()
$script:matched = 0

function Test-Cached($p, [string]$Label) {
    $cached = (Send $p $greedy).text
    $plain = Read-Uncached $p $prompt $length $context
    if ($cached -cne $plain) { throw "Cached generation differs from uncached at $Label" }
    if ($cached.Length -lt 20) { throw "Too little output at $Label to check a sliding window" }
    $script:matched++
    $cached
}

$p = Start-Worker $Worker
try {
    $null = Send $p $open
    $seen += Test-Cached $p 'initial weights'
    $null = Send $p @{op='step';windows=$window;rate=0.003}
    $seen += Test-Cached $p 'after one step'
    $null = Send $p @{op='step';windows=$window;rate=0.003}
    $trained = Test-Cached $p 'after two steps'
    $seen += $trained
    if (@($seen | Select-Object -Unique).Count -lt 2) { throw 'A weight change did not change the generation' }
    $null = Send $p @{op='save';path=$file;resume=$true;versioned=$true}
    $null = Send $p @{op='step';windows=$window;rate=0.003}
    $moved = Test-Cached $p 'after a step following the save'
    $null = Send $p @{op='restore';path=$file}
    $restored = Test-Cached $p 'after a restore'
    if ($restored -cne $trained -or $moved -ceq $trained) { throw 'Restore did not return to the saved weights' }
} finally { Stop-Worker $p; if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file } }

function Read-Sampled([string]$Exe) {
    $w = Start-Worker $Exe
    try {
        $null = Send $w $open
        $null = Send $w @{op='step';windows=$window;rate=0.003}
        $out = foreach ($seed in 91,92,91) { (Send $w @{op='generate';prompt=$prompt;length=$length;temperature=0.8;seed=$seed}).text }
        $out
    } finally { Stop-Worker $w }
}
$a = @(Read-Sampled $Worker)
if ($a[0] -cne $a[2] -or $a[0] -ceq $a[1]) { throw 'Seeded sampling does not replay or ignores the seed' }
if ($Reference) {
    $b = @(Read-Sampled $Reference)
    for ($i = 0; $i -lt 3; $i++) { if ($a[$i] -cne $b[$i]) { throw "Seeded sampling $i differs from the reference worker" } }
}
[pscustomobject]@{context=$context;generated_tokens=$length;prompt_tokens=$prompt.Length+1
    greedy_matches=$script:matched;sampling_replays=$a.Count;reference=[bool]$Reference}
