#Requires -Version 7.4
# LoRA adapters over the frozen GPT-2 on the tape (lora.blood, docs/lora.md), stage 1 of #41: GPT-2 small (12 layers, 768 channels,
# 50257 tokens, about 124M parameters) with generated weights, on the CPU. No model file, no network, no Python. Three processes
# share the folder runs/lora-<id>, so that the reloads are new sessions:
#   train   writes the base as a BTP1 file, trains a rank 8 adapter (alpha 16) on every projection of every layer for 40
#           steps of the generated rule, and checks the hash of the frozen base after init, the steps, an evaluation, a save,
#           a load and a merge, and that the unloaded model predicts what it predicted before
#   reload  reads the base, the adapter-only file and the merged BTP1 file: the held-out loss of the adapter file and of the
#           merged model, the refusal of another base, another tokenizer, a truncated file and a flipped byte
#   resume  loads the checkpoint saved after 20 steps with its optimizer state and trains the other 20 steps
# Bounds, fixed before the first run at this size and not loosened:
#   the held-out loss falls by at least 1.0 nats with the adapter; the unloaded predictions equal the original ones exactly;
#   the adapted predictions differ by more than 1e-4 (the adapter does something); the merged model and the adapter file agree
#   on the logits within 2e-5 (the bound of imports) and on the held-out loss within 4e-5 (the cross-entropy changes by at most
#   twice the largest logit change); the resumed run ends with the same adapter bytes as the run that did not stop.
# Not run in CI: the full model peaks near 4 GB, the base and merged files are 0.5 GB each and are deleted at the end. Run it alone, and
# take the bigmem lock first when other work shares the machine. -Small uses 2 layers, 128 channels and 300 tokens to check the script.
# Writes the raw output, hashes and metadata to a new folder in runs/.
param([switch]$Small)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = (New-Item -ItemType Directory -Path "$root/runs/lora-$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app","$dir/files" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
'Package { name: "lora_check", entry: "lora_check.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [] }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
Copy-Item "$PSScriptRoot/lora.blood.txt" "$dir/app/main.blood"
$shape = if ($Small) { @('2','128','300') } else { @('12','768','50257') }
$meta = [ordered]@{
    revision = git -C $root rev-parse HEAD
    dirty = [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
    blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
    shape = $shape -join 'x'
    program_sha256 = (Get-FileHash "$PSScriptRoot/lora.blood.txt").Hash
    library_sha256 = (Get-FileHash "$root/lora.blood").Hash
    bounds = 'held-out loss falls by 1.0; unloaded predictions exact; adapted differ by 1e-4; merged vs adapter logits 2e-5, loss 4e-5; resumed run bit-identical'
}
$outputs = @{}
Push-Location $dir
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    blood build lora_check.main --release -o lora.exe | Out-Null
    if ($LASTEXITCODE) { throw 'Build failed' }
    foreach ($mode in 'train','reload','resume') {
        $outputs[$mode] = @(./lora.exe @shape $mode "$dir/files")
        if ($LASTEXITCODE) { throw "Mode $mode exited with $LASTEXITCODE" }
        $outputs[$mode] | Set-Content "$dir/$mode.txt"
    }
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
    # The base and merged models are large; the adapter files stay with the record.
    Remove-Item "$dir/files/base.btp1","$dir/files/merged.btp1" -ErrorAction SilentlyContinue
}
$inv = [Globalization.CultureInfo]::InvariantCulture
function Fields($mode, $kind, $count) {
    $rows = @($outputs[$mode] | Where-Object { $_ -like "$kind,*" } | ForEach-Object { ,($_ -split ',') })
    foreach ($r in $rows) { if ($r.Count -ne $count) { throw "Bad $kind line in ${mode}: $($r -join ',')" } }
    $rows
}
function One($mode, $kind, $name, $count) {
    $hits = @(Fields $mode $kind $count | Where-Object { $_[1] -eq $name })
    if ($hits.Count -ne 1) { throw "Expected one $kind,$name line in $mode, got $($hits.Count)" }
    $hits[0][2]
}
function Num($mode, $kind, $name) { [double]::Parse((One $mode $kind $name 3),$inv) }
$before = Num train loss held_out_before
$after = Num train loss held_out_after
if (-not ($after -le $before - 1.0)) { throw "Held-out loss $before -> ${after}: a fall of at least 1.0 is required" }
if (-not ((Num train loss train_after) -lt (Num train loss train_before))) { throw 'Training loss did not fall' }
$ops = 'after_init','after_steps','after_eval','after_save','after_load','after_merge'
$baseLine = @($outputs.train | Where-Object { $_ -like 'base,*' })
if ($baseLine.Count -ne 1) { throw 'Expected one base line' }
$baseHash = ($baseLine[0] -split ',')[1]
$hashes = @(Fields train hash 4)
if ($hashes.Count -ne $ops.Count) { throw "Expected $($ops.Count) hash lines, got $($hashes.Count)" }
foreach ($op in $ops) {
    $h = @($hashes | Where-Object { $_[1] -eq $op })
    if ($h.Count -ne 1 -or $h[0][2] -ne $baseHash -or $h[0][3] -ne '1') { throw "The hash of the frozen base changed at $op" }
}
if ((Num train unload original_vs_unloaded) -ne 0) { throw 'Unloading did not restore the original predictions exactly' }
if (-not ((Num train unload original_vs_adapted) -gt 1e-4)) { throw 'The adapter does not change the predictions' }
$adapterHash = One train final adapter_params 3
if ((One train final loaded_params 3) -ne $adapterHash) { throw 'The adapter file does not load to the saved values' }
if ((One reload reload base 3) -ne $baseHash) { throw 'The reloaded base has another hash' }
if ((Num reload reload adapter_loss) -ne $after) { throw "Reloaded adapter loss $(Num reload reload adapter_loss) is not the trained $after" }
# Reported after the record is written, so that every other check runs and the output is kept when this one fails.
$logitsFailure = if ((Num reload reload merged_vs_adapter_logits) -le 2e-5) { $null } else { "Merged model differs from the adapter by $(Num reload reload merged_vs_adapter_logits) on the logits (bound 2e-5), the largest adapted logit is $(Num reload reload adapter_logits_max_abs)" }
if (-not ([math]::Abs((Num reload reload merged_loss) - $after) -le 4e-5)) { throw "Merged loss $(Num reload reload merged_loss) differs from the adapter loss $after" }
if (-not ((Num reload reload base_vs_merged_logits) -gt 1e-4)) { throw 'The merged model is not different from the base' }
$refusals = @{ control = 'loaded'; other_base = 'Base'; other_tokenizer = 'Tokenizer'; truncated = 'Malformed'; flipped_byte = 'Malformed' }
foreach ($k in $refusals.Keys) {
    $got = One reload refuse $k 3
    if ($got -ne $refusals[$k]) { throw "Refusal $k`: expected $($refusals[$k]), got $got" }
}
if ((One resume resume steps_restored 3) -ne '20' -or (One resume resume steps 3) -ne '40') { throw 'The resumed run did not restore 20 steps and end at 40' }
if ((One resume final resumed_params 3) -ne $adapterHash) { throw "The resumed adapter is not the one of the run that did not stop" }
$meta.finished_utc = [datetime]::UtcNow.ToString('o')
[ordered]@{ meta = $meta; train = $outputs.train; reload = $outputs.reload; resume = $outputs.resume } | ConvertTo-Json -Depth 4 | Set-Content "$dir/results.json"
$outputs.train + $outputs.reload + $outputs.resume | ForEach-Object { Write-Host $_ }
if ($logitsFailure) { throw $logitsFailure }
Write-Host "LoRA passed: held-out loss $before -> $after, the frozen base hash $baseHash unchanged after every operation, unloaded predictions exact, merged and adapter files agree, wrong base and tokenizer refused, resume bit-identical"
exit 0
