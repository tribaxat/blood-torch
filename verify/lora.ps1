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
#   on the held-out loss within 4e-5; the resumed run ends with the same adapter bytes as the run that did not stop; and the
#   logits of the adapter forward and of the merged model are each within a bound B of a float64 forward of the adapted model
#   (derivation below), so that they are within B_adapter + B_merged of each other. The 2e-5 of imports is not the bound here: the
#   first run of this script measured 7.4e-4 between the two at this size, and that bound had no derivation for a trained adapter.
#   It is recorded and the unit tests keep 2e-5 on the tiny model.
#
# The largest attention score and the largest value entry of the float64 forward are recorded (reload,attention_score_max and
# reload,value_max): softmax amplifies the rounding of large scores. The first bound leaves that out and failed; the second (step 4
# below) includes it.
#
# Derivation of B (committed before the run that checks it; when it fails, report it, never widen it). It is the model of the
# stress bound of #141 (docs/gpt2-tape.md), with the quantities measured on the float64 forward of the adapted model:
#   e = 2^-23 (the FP32 machine epsilon), L the layers, W the width, S the largest absolute value of the final residual stream,
#   sigma the smallest row standard deviation of that stream, R the largest 2-norm of a token embedding row, G the largest norm gain
#   (1 here: init_flat has gains 1 and biases 0, and the adapter touches only the four projections).
#   1. Each of the 2L residual additions rounds the stream by at most e*S/2, and the roundings inside a block (the four dense
#      products, the adapter path scale*(x.A).B, attention, GELU) are allowed the same again: e*S per addition. The adapter path
#      adds no residual addition and its rounding is of that kind. The delta is large (B reaches about 0.4, more than the base
#      weights), which the model covers only through S, the size of the stream it feeds: the assumption is tested by the run.
#   2. The final norm divides by at least sigma and multiplies by at most G, so the row is off by at most sqrt(W)*2L*e*S*G/sigma
#      in the 2-norm, and a logit by Cauchy-Schwarz with R:
#          B_adapter = 2L * e * S * G * sqrt(W) * R / sigma
#   3. The merged model holds W + scale*A.B rounded to FP32 in every selected weight, a relative e/2 per weight, which is one more
#      rounding of the kind inside a block: another e*S/2 per addition, so
#          B_merged = 3L * e * S * G * sqrt(W) * R / sigma
#      The rounding of the merged weights alone is also recorded (merged_weights_vs_f64: the float64 forward of the merged file
#      against the float64 forward of the adapter); it is not bounded on its own.
#   The model leaves out amplification through attention and softmax, the error of the row standard deviation and the rounding of
#   the head product, as for #141. The factors 2 and 3 are assumptions that this run tests, not a proof.
#
# FIRST BOUND FAILED, SECOND BOUND (2027-01-01, owner decision): the first bound above was checked at GPT-2 small at revision
# fb2090f and the adapter forward missed it: 7.28e-4 against B_adapter = 6.67e-4 (merged against float64 9.2e-6 and merged against
# the adapter 7.4e-4 passed). That run recorded S = 37501 and attention_score_max M = 7407. The second bound below was written with
# those two numbers and the 7.28e-4 known, so that it is not a blind prediction: its attention term is the part the first model left
# out, and it was added because of that run. It is committed before the run that checks it, at the same fixture (same rate, same 40
# steps, same seed). If it fails, report it; never widen it or derive a third one to fit.
#   4. Attention. A score is the scaled dot product q.k/8 of two rows of 64 values. Assumption A1: the FP32 forward's absolute error
#      in every score is at most e*M, with M the largest absolute scaled score of the float64 forward over all blocks (one FP32 step
#      of the largest score, which also has to cover the error q and k inherit from the stream). The softmax of scores that move
#      by at most d moves its weights by at most 2d in the 1-norm (the Jacobian diag(p)-p.p^T has an infinity-to-1 norm of 2:
#      sum of p_i*|d_i - p.d| is at most 2*max|d|), so the attention output of one row moves by at most 2*e*M*V, with V the
#      largest absolute value entry of the value
#      part of any qkv projection of the float64 forward (recorded as value_max; not known before this run). Assumption A2: this
#      error enters the residual stream with a gain of at most 1 through the output projection and the later blocks (the
#      model does not bound the weights of the output projection or its adapter path). It adds
#      2*L*e*M*V to the error of the stream, in the same unit as 2L*e*S, so with the same final norm and head as in 2.:
#          B_adapter = 2L * e * (S + M*V) * G * sqrt(W) * R / sigma
#          B_merged  = L * e * (3*S + 2*M*V) * G * sqrt(W) * R / sigma
#      (the merged weights are still one more half rounding per addition, 3 against 2, and the attention term is the same).
#      Merged against adapter is within B_adapter + B_merged. Also not modelled, as before: the error of sigma, the head product,
#      the LayerNorm and GELU amplification beyond S, and weights of the output projection above 1. The bound can be loose by
#      orders of magnitude when the softmax is not saturated, because M and V are maxima over the whole run; that is the price of
#      a bound that uses only recorded maxima.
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
    bounds = 'held-out loss falls by 1.0; unloaded predictions exact; adapted differ by 1e-4; merged vs adapter loss 4e-5; adapter and merged logits within the derived bound of a float64 forward (second bound: adapter 2L*e*(S+M*V), merged L*e*(3S+2M*V), times sqrt(W)*R/sigma; the first bound without M*V failed at fb2090f); resumed run bit-identical'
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
# The bound of the derivation at the top. Reported after the record is written, so that every other check runs and the output is
# kept when this one fails.
$eps = [math]::Pow(2,-23)
$layers = [double]$shape[0]
$streamMax = Num reload reload stream_max
$attnTerm = (Num reload reload attention_score_max)*(Num reload reload value_max)
$scaleB = $eps*1.0*[math]::Sqrt([double]$shape[1])*(Num reload reload wte_norm_max)/(Num reload reload sigma_min)
$boundAdapter = 2*$layers*$scaleB*($streamMax + $attnTerm)
$boundMerged = $layers*$scaleB*(3*$streamMax + 2*$attnTerm)
$boundFirstAdapter = 2*$layers*$scaleB*$streamMax   # the first bound, recorded for comparison only
$meta.logit_bound_adapter_first = $boundFirstAdapter
$meta.logit_bound_adapter = $boundAdapter
$meta.logit_bound_merged = $boundMerged
Write-Host "Logit bounds against float64: adapter $boundAdapter, merged $boundMerged (first bound of the adapter $boundFirstAdapter; attention score max $(Num reload reload attention_score_max), value max $(Num reload reload value_max), stream $(Num reload reload stream_max), sigma $(Num reload reload sigma_min), embedding norm $(Num reload reload wte_norm_max))"
$logitFailures = @()
if (-not ((Num reload reload adapter_vs_f64) -le $boundAdapter)) { $logitFailures += "Adapter forward differs from float64 by $(Num reload reload adapter_vs_f64), bound $boundAdapter" }
if (-not ((Num reload reload merged_vs_f64) -le $boundMerged)) { $logitFailures += "Merged model differs from float64 by $(Num reload reload merged_vs_f64), bound $boundMerged" }
if (-not ((Num reload reload merged_vs_adapter_logits) -le $boundAdapter + $boundMerged)) { $logitFailures += "Merged model differs from the adapter by $(Num reload reload merged_vs_adapter_logits), bound $($boundAdapter + $boundMerged)" }
$logitsFailure = $logitFailures -join '; '
if (-not ([math]::Abs((Num reload reload merged_loss) - $after) -le 4e-5)) { throw "Merged loss $(Num reload reload merged_loss) differs from the adapter loss $after" }
if (-not ((Num reload reload base_vs_merged_logits) -gt 1e-4)) { throw 'The merged model is not different from the base' }
# A damaged file is refused at the position of its own hash: the last 32 bytes, or the 32 before the end of the truncated file.
$adapterBytes = [int](One train file adapter.btl 3)
$refusals = @{ control = 'loaded'; other_base = 'Base'; other_tokenizer = 'Tokenizer'; truncated = "Malformed@$($adapterBytes-33)"; flipped_byte = "Malformed@$($adapterBytes-32)" }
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
Write-Host "LoRA passed: held-out loss $before -> $after, the frozen base hash $baseHash unchanged after every operation, unloaded predictions exact, merged and adapter files agree (loss 4e-5, logits within the float64 bounds), wrong base and tokenizer refused, resume bit-identical"
exit 0
