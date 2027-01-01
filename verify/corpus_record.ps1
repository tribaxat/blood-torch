#Requires -Version 7.4
# Checks corpus/record.json and corpus/manifest.json. Downloads nothing and
# needs no GPU. With -Shards <folder> it also hashes the downloaded shards, and with
# -Benchmarks <folder> the downloaded benchmark files (named repository__path, with / as _).
# The self-tests run the near-duplicate method on synthetic text in a new
# folder under runs/, including a planted copy of a held-out document.
param([string]$Shards,[string]$Benchmarks)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$record=Get-Content -Raw "$root/corpus/record.json" | ConvertFrom-Json
$manifest=Get-Content -Raw "$root/corpus/manifest.json" | ConvertFrom-Json

function Test-Record($record,$manifest) {
    $e=@()
    if ($record.corpus.chosen_by -ne 'owner' -or !$record.corpus.choice_evidence.source) { $e+='corpus choice has no stated evidence' }
    $comment='^https://github\.com/tribaxat/blood-torch/issues/137#issuecomment-\d+$'
    $day={ param($d) $t=[datetime]::MinValue; [datetime]::TryParseExact([string]$d,'yyyy-MM-dd',[cultureinfo]::InvariantCulture,'None',[ref]$t) }
    if ($record.corpus.choice_evidence.link -notmatch $comment) { $e+='corpus choice link is not a comment on issue 137' }
    if ($record.risk_acceptance.status -ne 'accepted') { $e+='risk_acceptance is not accepted' }
    elseif ($record.risk_acceptance.link -notmatch $comment -or !(& $day $record.risk_acceptance.date) -or $record.risk_acceptance.by -ne 'owner') { $e+='accepted risk has no owner, date or GitHub comment link' }
    if ($record.corpus.revision -notmatch '^[0-9a-f]{40}$') { $e+='revision is not a commit' }
    if ($manifest.revision -ne $record.corpus.revision) { $e+='manifest revision differs from record' }
    if ($manifest.config -ne $record.corpus.config) { $e+='manifest config differs from record' }
    if (!@($record.terms).Count) { $e+='no terms recorded' }
    foreach ($t in $record.terms) {
        if ($t.read -notmatch '^\d{4}-\d{2}-\d{2}$') { $e+="terms '$($t.name)' have no read date" }
        if ($t.url -notmatch '^https://' -or !$t.says) { $e+="terms '$($t.name)' have no url or summary" }
    }
    foreach ($p in $record.parts) {
        if ($p.status -notin 'included','not_used','excluded') { $e+="part $($p.path) has status $($p.status)" }
        if ($p.status -ne 'included' -and !$p.reason) { $e+="part $($p.path) is not included and has no reason" }
        if (!$p.terms) { $e+="part $($p.path) has no terms" }
    }
    $included=@($record.parts | Where-Object status -eq 'included').path
    $used=@($manifest.shards | Where-Object use -eq 'subset').path
    if (!$included.Count -or (Compare-Object $included $used)) { $e+='included parts differ from the manifest shards in use' }
    if ($record.split.heldout_rule -notmatch 'SHA-256' -or !$record.near_duplicate_method.shingle) { $e+='split or method missing' }
    $prev=$null
    foreach ($s in $record.steps) {
        foreach ($k in 'before','after') {
            $v=$s.$k
            if ($v -isnot [int64] -and $v -isnot [int] -and $v -ne 'pending') { $e+="step $($s.id) $k is neither a count nor pending" }
        }
        if ($s.before -isnot [string] -and $s.after -isnot [string] -and $s.after -gt $s.before) { $e+="step $($s.id) adds documents" }
        if ($prev -and $prev.after -isnot [string] -and $s.before -isnot [string] -and $prev.after -ne $s.before) { $e+="step $($s.id) does not start where $($prev.id) ended" }
        $prev=$s
    }
    $st=@{}; foreach ($s in $record.steps) { $st[$s.id]=$s }
    $num={ param($v) $v -is [int64] -or $v -is [int] }
    # A pending step may not be followed by a counted one.
    $pend=$false
    foreach ($s in $record.steps) {
        if ($s.before -is [string]) { $pend=$true } elseif ($pend) { $e+="step $($s.id) has counts after a pending step" }
    }
    if (& $num $st.heldout.after) {
        $r=$record.counts_run
        if (!$r) { $e+='counts are filled without counts_run' }
        else {
            if ($st.subset.before -ne $r.rows_in_shards) { $e+='subset before differs from the rows of the shards' }
            if ($st.heldout.before - $st.heldout.after -ne $r.heldout_documents) { $e+='held-out documents differ from the carved count' }
            if ($st.subset.after -ne $r.subset_documents) { $e+='subset after differs from counts_run' }
            if ($r.subset_tokens -gt 1000000000) { $e+='subset holds more than 1,000,000,000 tokens' }
            if ($st.heldout_overlap.before - $st.heldout_overlap.after -ne $r.heldout_overlap_removed) { $e+='held-out overlap removals differ from counts_run' }
            if (& $num $st.benchmark.after) {
                if ($st.benchmark.before - $st.benchmark.after -ne $r.benchmark_removed) { $e+='benchmark removals differ from counts_run' }
                if (& $num $st.near_duplicate.after) {
                    if ($st.near_duplicate.before - $st.near_duplicate.after -ne $r.near_duplicate_removed) { $e+='near-duplicate removals differ from counts_run' }
                    if ($r.after_near_duplicate_tokens -isnot [int64] -and $r.after_near_duplicate_tokens -isnot [int] -or $r.after_near_duplicate_tokens -gt $r.subset_tokens - $r.heldout_tokens) { $e+='tokens after the last step are missing or exceed the subset' }
                }
                $b=$record.benchmark_text
                $files=@($b.files)
                if (!$files.Count) { $e+='benchmark step is counted without benchmark files' }
                if ((@($files | Measure-Object bytes -Sum).Sum) -ne 18026527) { $e+='benchmark bytes do not sum to 18026527' }
                if ($b.use -notmatch 'decontamination only') { $e+='benchmark use is not stated as decontamination only' }
                if ((@($files | Measure-Object rows -Sum).Sum) -ne $r.benchmark_references) { $e+='benchmark rows differ from counts_run references' }
                foreach ($f in $files) {
                    if ($f.sha256 -notmatch '^[0-9a-f]{64}$') { $e+="benchmark file $($f.path) has no SHA-256" }
                    if ($f.revision -notmatch '^[0-9a-f]{40}$' -or $f.bytes -le 0 -or !$f.fields) { $e+="benchmark file $($f.path) lacks revision, size or fields" }
                    if ($f.licence_status -notin 'read','read_on_main','not_read' -or !$f.licence) { $e+="benchmark file $($f.path) has no licence status" }
                    if ($f.licence_status -in 'read','read_on_main' -and ($f.licence_read -notmatch '^\d{4}-\d{2}-\d{2}$' -or $f.licence_source -notmatch '^https://')) { $e+="benchmark file $($f.path) licence is read without a date or source" }
                }
            }
            if (!$r.python -or !$r.pyarrow -or !$r.helper -or !$r.command) { $e+='counts_run has no tool versions or command' }
        }
        $pl=@($record.isolation_check.planted)
        if (!$pl.Count) { $e+='counts are filled without an isolation check' }
        foreach ($x in $pl) { if ($x.found -ne $x.must) { $e+="planted $($x.name) was $($x.found), not $($x.must)" } }
        if (!@($pl | Where-Object must -eq 'heldout_overlap').Count -or !@($pl | Where-Object must -eq 'kept').Count) { $e+='isolation check lacks a planted copy or a control' }
    }
    $seen=@{}
    $sum=0L
    foreach ($s in $manifest.shards) {
        if ($s.sha256 -notmatch '^[0-9a-f]{64}$') { $e+="shard $($s.path) has no SHA-256" }
        if ($s.size -isnot [int64] -or $s.size -le 0) { $e+="shard $($s.path) has no size" }
        if ($seen[$s.path]) { $e+="shard $($s.path) listed twice" }
        $seen[$s.path]=1; $sum+=$s.size
    }
    if (@($manifest.shards).Count -ne 14 -or $sum -ne 28518193415) { $e+="manifest holds $(@($manifest.shards).Count) shards and $sum bytes, not 14 and 28518193415" }
    $e
}

# Shards are matched by file name. A missing shard outside the run subset is skipped on purpose.
function Test-Shards($manifest,$dir) {
    $e=@()
    foreach ($s in $manifest.shards) {
        $f=Join-Path $dir ($s.path -replace '^.*/','')
        if (!(Test-Path -LiteralPath $f)) { if ($s.use -eq 'subset') { $e+="missing $f" }; continue }
        if ((Get-Item -LiteralPath $f).Length -ne $s.size) { $e+="size of $f differs"; continue }
        if ((Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash.ToLower() -ne $s.sha256) { $e+="hash of $f differs" }
    }
    $e
}

# Benchmark files are found by repository and path: owner_name__dir_file.
function Test-Benchmarks($files,$dir) {
    $e=@()
    foreach ($b in $files) {
        $f=Join-Path $dir (($b.repository -replace '/','_') + '__' + ($b.path -replace '/','_'))
        if (!(Test-Path -LiteralPath $f)) { $e+="missing $f"; continue }
        if ((Get-Item -LiteralPath $f).Length -ne $b.bytes) { $e+="size of $f differs"; continue }
        if ((Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash.ToLower() -ne $b.sha256) { $e+="hash of $f differs" }
    }
    $e
}

function Get-Shingles([string]$text) {
    $w=@([regex]::Matches($text.ToLowerInvariant(),'[a-z0-9]+').Value)
    $set=[Collections.Generic.HashSet[string]]::new()
    if ($w.Count -lt 8) { [void]$set.Add($w -join ' '); return ,$set }
    for ($i=0; $i+8 -le $w.Count; $i++) { [void]$set.Add($w[$i..($i+7)] -join ' ') }
    ,$set
}
function Get-Overlap($a,$b) { $n=0; foreach ($x in $a) { if ($b.Contains($x)) { $n++ } }; $n }
# Reference test against a held-out or benchmark document.
function Test-NearDuplicate($ref,$doc) {
    $n=Get-Overlap $ref $doc
    $n -gt 0 -and ($n/$ref.Count -ge 0.5 -or $n/$doc.Count -ge 0.5)
}
# Returns the clean ids and the removed ids of each step.
function Select-Clean($train,$heldout,$benchmark) {
    $h=@{}; foreach ($d in $heldout) { $h[$d.id]=Get-Shingles $d.text }
    $b=@{}; foreach ($d in $benchmark) { $b[$d.id]=Get-Shingles $d.text }
    $steps=[ordered]@{heldout_overlap=@(); benchmark=@(); near_duplicate=@()}
    $keep=@()
    foreach ($d in $train) {
        $s=Get-Shingles $d.text
        if (@($h.Values | Where-Object { Test-NearDuplicate $_ $s }).Count) { $steps.heldout_overlap+=$d.id }
        elseif (@($b.Values | Where-Object { Test-NearDuplicate $_ $s }).Count) { $steps.benchmark+=$d.id }
        else { $keep+=[pscustomobject]@{id=$d.id;shingles=$s} }
    }
    $kept=@()
    foreach ($d in $keep) {
        $dup=$false
        foreach ($k in $kept) {
            $n=Get-Overlap $k.shingles $d.shingles
            if ($n -gt 0 -and $n/($k.shingles.Count+$d.shingles.Count-$n) -ge 0.8) { $dup=$true; break }
        }
        if ($dup) { $steps.near_duplicate+=$d.id } else { $kept+=$d }
    }
    [pscustomobject]@{kept=@($kept.id);steps=$steps}
}

function Assert($cond,$msg) { if (!$cond) { throw "Failed: $msg" } }
function Assert-Fails($e,$pattern,$msg) { Assert (@($e | Where-Object { $_ -match $pattern }).Count -gt 0) "$msg (got: $($e -join '; '))" }

# 1. The committed record and manifest.
$errors=Test-Record $record $manifest
if ($errors) { throw "Record invalid: $($errors -join '; ')" }
"record ok: $(@($manifest.shards).Count) shards, steps pending: $(@($record.steps | Where-Object { $_.before -is [string] }).Count) of $(@($record.steps).Count)"
if ($Shards) {
    $errors=Test-Shards $manifest $Shards
    if ($errors) { throw "Shards invalid: $($errors -join '; ')" }
    'shards ok'
}
if ($Benchmarks) {
    $errors=Test-Benchmarks $record.benchmark_text.files $Benchmarks
    if ($errors) { throw "Benchmark files invalid: $($errors -join '; ')" }
    'benchmark files ok'
}

# 2. Counterexamples for the record and the manifest.
function Copy-Deep($o) { $o | ConvertTo-Json -Depth 20 | ConvertFrom-Json }
$m=Copy-Deep $manifest; $m.shards[3].sha256='00'
Assert-Fails (Test-Record $record $m) 'no SHA-256' 'a malformed hash passed'
$m=Copy-Deep $manifest; $m.shards[3].path=$m.shards[2].path
Assert-Fails (Test-Record $record $m) 'listed twice' 'a duplicate shard passed'
$m=Copy-Deep $manifest; $m.shards=@($m.shards | Select-Object -First 13)
Assert-Fails (Test-Record $record $m) 'holds 13' 'a missing shard passed'
$r=Copy-Deep $record; $r.terms[0].read=''
Assert-Fails (Test-Record $r $manifest) 'no read date' 'a missing read date passed'
$r=Copy-Deep $record; $r.steps[2].before=10; $r.steps[2].after=11
Assert-Fails (Test-Record $r $manifest) 'adds documents' 'a step that adds documents passed'
$r=Copy-Deep $record; $r.steps[1].after=5; $r.steps[2].before=6
Assert-Fails (Test-Record $r $manifest) 'does not start' 'a broken count chain passed'
$r=Copy-Deep $record; $r.parts[0].status='unclear'
Assert-Fails (Test-Record $r $manifest) 'status unclear' 'an unclear part passed'
$r=Copy-Deep $record; $r.corpus.choice_evidence.source=''
Assert-Fails (Test-Record $r $manifest) 'no stated evidence' 'a choice without evidence passed'
$r=Copy-Deep $record; $r.corpus.choice_evidence.link='pending'
Assert-Fails (Test-Record $r $manifest) 'choice link' 'a pending choice link passed'
$r=Copy-Deep $record; $r.corpus.choice_evidence.link='http://github.com/tribaxat/blood-torch/issues/137#issuecomment-1'
Assert-Fails (Test-Record $r $manifest) 'choice link' 'a non-https choice link passed'
$r=Copy-Deep $record; $r.corpus.choice_evidence.link='https://github.com/tribaxat/blood-torch/issues/137'
Assert-Fails (Test-Record $r $manifest) 'choice link' 'a choice link to the issue without a comment passed'
$r=Copy-Deep $record; $r.risk_acceptance.status='pending'
Assert-Fails (Test-Record $r $manifest) 'not accepted' 'a pending risk acceptance passed'
$r=Copy-Deep $record; $r.risk_acceptance.link=''
Assert-Fails (Test-Record $r $manifest) 'accepted risk' 'an accepted risk without a link passed'
$r=Copy-Deep $record; $r.risk_acceptance.date=''
Assert-Fails (Test-Record $r $manifest) 'accepted risk' 'an accepted risk without a date passed'
$r=Copy-Deep $record; $r.risk_acceptance.date='2027-13-45'
Assert-Fails (Test-Record $r $manifest) 'accepted risk' 'an accepted risk with an impossible date passed'
$r=Copy-Deep $record; $r.risk_acceptance.link='https://github.com/tribaxat/other/issues/137#issuecomment-1'
Assert-Fails (Test-Record $r $manifest) 'accepted risk' 'an accepted risk linking another repository passed'
$r=Copy-Deep $record; $r.risk_acceptance.by='agent'
Assert-Fails (Test-Record $r $manifest) 'accepted risk' 'an accepted risk not by the owner passed'
$r=Copy-Deep $record; $r.isolation_check.planted[0].found='kept'
Assert-Fails (Test-Record $r $manifest) 'was kept, not heldout_overlap' 'a planted copy that survived passed'
$r=Copy-Deep $record; $r.isolation_check.planted=@($r.isolation_check.planted | Where-Object must -ne 'kept')
Assert-Fails (Test-Record $r $manifest) 'lacks a planted copy or a control' 'an isolation check without a control passed'
$r=Copy-Deep $record; $r.counts_run.heldout_documents=1033
Assert-Fails (Test-Record $r $manifest) 'held-out documents differ' 'a held-out count that does not match passed'
$r=Copy-Deep $record; $r.counts_run.heldout_overlap_removed=79
Assert-Fails (Test-Record $r $manifest) 'overlap removals differ' 'an overlap count that does not match passed'
$r=Copy-Deep $record; $r.counts_run.near_duplicate_removed=4711
Assert-Fails (Test-Record $r $manifest) 'near-duplicate removals differ' 'a duplicate count that does not match passed'
$r=Copy-Deep $record; $r.counts_run.subset_tokens=1000000001
Assert-Fails (Test-Record $r $manifest) 'more than 1,000,000,000' 'an oversized subset passed'
$r=Copy-Deep $record; $r.counts_run.pyarrow=''
Assert-Fails (Test-Record $r $manifest) 'no tool versions' 'counts without a tool version passed'
$r=Copy-Deep $record; $r.counts_run.benchmark_removed=29
Assert-Fails (Test-Record $r $manifest) 'benchmark removals differ' 'a benchmark count that does not match passed'
$r=Copy-Deep $record; $r.steps[3].before='pending'; $r.steps[3].after='pending'
Assert-Fails (Test-Record $r $manifest) 'after a pending step' 'a count after a pending step passed'
$r=Copy-Deep $record; $r.counts_run.after_near_duplicate_tokens=$r.counts_run.subset_tokens
Assert-Fails (Test-Record $r $manifest) 'tokens after the last step' 'a token total above the subset passed'
$r=Copy-Deep $record; $r.benchmark_text.files[0].sha256='00'
Assert-Fails (Test-Record $r $manifest) 'has no SHA-256' 'a benchmark file with a malformed hash passed'
$r=Copy-Deep $record; $r.benchmark_text.files[0].licence_status='guessed'
Assert-Fails (Test-Record $r $manifest) 'no licence status' 'a guessed benchmark licence passed'
$r=Copy-Deep $record; $r.benchmark_text.files[0].licence_status='read'; $r.benchmark_text.files[0].licence_read=''
Assert-Fails (Test-Record $r $manifest) 'read without a date' 'a licence read without a date passed'
$r=Copy-Deep $record; $r.benchmark_text.use='training'
Assert-Fails (Test-Record $r $manifest) 'decontamination only' 'a benchmark use other than decontamination passed'
$r=Copy-Deep $record; $r.benchmark_text.files[0].rows+=1
Assert-Fails (Test-Record $r $manifest) 'benchmark rows differ' 'a row count that does not match the run passed'
$r=Copy-Deep $record; $r.benchmark_text.files[0].bytes+=1
Assert-Fails (Test-Record $r $manifest) 'do not sum' 'a benchmark byte total that does not match passed'
'record counterexamples ok'

# 3. A changed byte in a shard fails the hash check; the unchanged shard passes.
$dir="$root/runs/corpus-record-$([guid]::NewGuid().ToString('N').Substring(0,8))"
New-Item -ItemType Directory $dir | Out-Null
try {
    $bytes=[byte[]](1..200)
    [IO.File]::WriteAllBytes("$dir/a.parquet",$bytes)
    $fm=[pscustomobject]@{shards=@([pscustomobject]@{path='x/a.parquet';size=200;sha256=(Get-FileHash "$dir/a.parquet").Hash.ToLower();use='subset'})}
    Assert (!(Test-Shards $fm $dir)) 'an intact shard failed'
    $bytes[100]=$bytes[100] -bxor 1
    [IO.File]::WriteAllBytes("$dir/a.parquet",$bytes)
    Assert-Fails (Test-Shards $fm $dir) 'hash of .* differs' 'a changed byte passed'
    Remove-Item "$dir/a.parquet"
    Assert-Fails (Test-Shards $fm $dir) 'missing' 'a missing shard passed'
    'shard hash check ok'
    [IO.File]::WriteAllBytes("$dir/o_r__d_a.parquet",[byte[]](1..50))
    $bf=@([pscustomobject]@{repository='o/r';path='d/a.parquet';bytes=50;sha256=(Get-FileHash "$dir/o_r__d_a.parquet").Hash.ToLower()})
    Assert (!(Test-Benchmarks $bf $dir)) 'an intact benchmark file failed'
    $bf[0].sha256='0'*64
    Assert-Fails (Test-Benchmarks $bf $dir) 'hash of .* differs' 'a wrong benchmark hash passed'
    'benchmark hash check ok'

    # 4. Decontamination on synthetic text: a planted copy must be found and removed.
    $rng=[Random]::new(137)
    $words=1..400 | ForEach-Object { 'w' + $_ }
    function New-Doc($n) { (1..$n | ForEach-Object { $words[$rng.Next(400)] }) -join ' ' }
    $held=@(1..3 | ForEach-Object { [pscustomobject]@{id="h$_";text=New-Doc 60} })
    $bench=@([pscustomobject]@{id='b1';text=New-Doc 40})
    $train=@(1..10 | ForEach-Object { [pscustomobject]@{id="t$_";text=New-Doc 60} })
    $words2=$held[0].text -split ' '
    $near=($words2[0..29] + 'zz1' + $words2[31..59]) -join ' '   # one word changed
    $train+=[pscustomobject]@{id='plant_exact';text=$held[0].text}
    $train+=[pscustomobject]@{id='plant_near';text=$near}
    $train+=[pscustomobject]@{id='plant_inside';text=(New-Doc 30) + ' ' + $held[1].text + ' ' + (New-Doc 30)}
    $train+=[pscustomobject]@{id='plant_bench';text=$bench[0].text.ToUpper()}
    $train+=[pscustomobject]@{id='dup_a';text=New-Doc 60}
    $train+=[pscustomobject]@{id='dup_b';text=$train[-1].text + ' extra'}
    # Partial overlap below 0.5 of both documents must survive: 20 of 60 words are shared.
    $train+=[pscustomobject]@{id='partial_keep';text=($held[2].text -split ' ' | Select-Object -First 20) -join ' '}
    $train[-1].text+=' '+(New-Doc 40)
    $train+=[pscustomobject]@{id='short_same';text='Hello world'}
    $train+=[pscustomobject]@{id='short_other';text='Goodbye world'}
    $held+=[pscustomobject]@{id='h_short';text='hello, WORLD!'}
    $res=Select-Clean $train $held $bench
    $ho=$res.steps.heldout_overlap; $bd=$res.steps.benchmark; $nd=$res.steps.near_duplicate
    Assert ((@($ho | Sort-Object) -join ',') -eq 'plant_exact,plant_inside,plant_near,short_same') "held-out copies found: $($ho -join ',')"
    Assert ((@($bd) -join ',') -eq 'plant_bench') "benchmark copies found: $($bd -join ',')"
    Assert ((@($nd) -join ',') -eq 'dup_b') "near-duplicates found: $($nd -join ',')"
    Assert (@($res.kept | Where-Object { $_ -like 'plant*' -or $_ -eq 'short_same' -or $_ -eq 'dup_b' }).Count -eq 0) 'a planted copy survived'
    Assert (@($res.kept | Where-Object { $_ -like 't*' -or $_ -eq 'dup_a' -or $_ -eq 'short_other' -or $_ -eq 'partial_keep' }).Count -eq 13) 'a clean document was removed'
    # The counterexample: without the held-out set nothing planted is found.
    $none=Select-Clean $train @() @()
    Assert (!$none.steps.heldout_overlap.Count -and $none.kept -contains 'plant_exact') 'the control removed a planted copy'
    "decontamination ok: before $($train.Count), held-out overlap -$($ho.Count), benchmark -$($bd.Count), near-duplicate -$($nd.Count), after $($res.kept.Count)"
} finally { Remove-Item -Recurse -Force $dir }
'corpus record check passed'
exit 0
