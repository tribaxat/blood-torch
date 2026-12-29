#Requires -Version 7.4

# A missing reading cannot establish that the device is idle. The driver owns retries.
function Test-ComparisonLoad($Readings, [int]$Limit) {
    if (@($Readings).Count -ne 4) { return $false }
    foreach ($reading in $Readings) {
        if ("$reading" -notmatch '^(100|[1-9]?[0-9])$' -or [int]$reading -ge $Limit) { return $false }
    }
    $true
}
# The driver and reporter both reconstruct this plan before inspecting program output.
function Get-ComparisonPlan([bool]$HaveCuda, [bool]$Smoke) {
    $cases = @()
    foreach ($g in 's','l') {
        foreach ($v in 'nn','nt','tn','tt') { $cases += [pscustomobject]@{ case = "matmul_${v}_$g"; device = 'cpu' } }
        foreach ($v in 'axis0','axis1') { $cases += [pscustomobject]@{ case = "sum_${v}_$g"; device = 'cpu' } }
        foreach ($k in 'add','mul') { foreach ($v in 'contiguous','row','column') { $cases += [pscustomobject]@{ case = "${k}_${v}_$g"; device = 'cpu' } } }
    }
    foreach ($c in 'gpt_l2w64_r16_c32','gpt_l2w64_r16_c128','gpt_l2w64_r4_c512','gpt_l4w128_r8_c128') { $cases += [pscustomobject]@{ case = $c; device = 'cpu' } }
    if ($haveCuda) {
        foreach ($g in 'small','large') { foreach ($c in 'add_bcast','mul','sum_axis0','matmul','forward','backward') { $cases += [pscustomobject]@{ case = "cuda_${g}_$c"; device = 'cuda' } } }
    }
    # One job per case and thread setting: "1" is one thread on both sides, "all" the default of each side.
    $jobs = foreach ($c in $cases) {
        if ($c.device -eq 'cpu') { foreach ($t in '1','all') { [pscustomobject]@{ case = $c.case; config = $t; device = 'cpu' } } }
        else { [pscustomobject]@{ case = $c.case; config = 'device'; device = 'cuda' } }
    }
    foreach ($job in $jobs) {
        $name = $job.case
        $blood = @('library')
        $torch = @('library')
        $checks = @('pytorch:result_vs_bloodtorch')
        if ($name -like 'gpt_*') {
            $reps = switch ($name) {
                'gpt_l2w64_r16_c32' { 10 }
                'gpt_l2w64_r16_c128' { 3 }
                default { 2 }
            }
            $blood = @('specialized','composed')
            $torch = @('eager','compiled')
            $checks = foreach ($v in $torch) {
                "pytorch:$v.clipping_active"
                foreach ($b in $blood) {
                    foreach ($field in 'loss0','norm','loss1','norm1','loss2','norm2','loss3','norm3','gradient_per_parameter_max_ratio') {
                        "pytorch:${v}_vs_$b.$field"
                    }
                }
            }
        } elseif ($job.device -eq 'cuda') {
            $large = $name -like 'cuda_large_*'
            $reps = if ($large) { 10 } else { 200 }
            if ($name -like '*_matmul') {
                $checks += 'pytorch:random_pytorch_vs_float64','pytorch:random_bloodtorch_vs_float64'
            } elseif ($name -match '_(forward|backward)$') {
                $back = $name -like '*_backward'
                $reps = if ($large) { 3 } elseif ($back) { 50 } else { 100 }
                $torch += 'compiled'
                $checks = foreach ($prefix in '','compiled.') {
                    "pytorch:${prefix}loss_vs_bloodtorch"
                    if ($back) { "pytorch:${prefix}grad_w_vs_bloodtorch"; "pytorch:${prefix}grad_b_vs_bloodtorch" }
                }
            }
        } else {
            $large = $name -like '*_l'
            $mm = $name -like 'matmul_*'
            $reps = if ($mm) { if ($large) { 2 } else { 100 } } elseif ($large) { 5 } else { 200 }
            if ($job.config -eq 'all') { $blood += 'parallel' }
            if (!$mm) { $blood += 'into' }
            foreach ($v in $blood) {
                if ($v -ne 'library') { $checks += "bloodtorch:${v}_vs_library","pytorch:${v}_result_vs_bloodtorch" }
            }
        }
        [pscustomobject][ordered]@{
            case = $name; config = $job.config; device = $job.device
            bloodtorch = $blood; pytorch = $torch; checks = $checks
            reps = if ($Smoke) { 1 } else { $reps }
        }
    }
}

function Assert-ComparisonPlan($Meta, $Checks, $Unavailable, $Windows, $Activity, [switch]$BeforeTiming) {
    if ($Meta.protocol_version -ne 3) { throw 'Expected protocol version 3 with a verifiable plan' }
    if ($Meta.smoke -isnot [bool] -or $Meta.cuda -isnot [bool] -or $Meta.gpu_sample_interval_ms -ne 10 -or
        $Meta.rounds -ne $(if ($Meta.smoke) { 1 } else { 3 }) -or
        $Meta.warmup_windows -ne $(if ($Meta.smoke) { 1 } else { 2 }) -or
        $Meta.sample_windows -ne $(if ($Meta.smoke) { 2 } else { 5 }) -or
        $Meta.parallel_workers -lt 1 -or $Meta.parallel_workers -ne $Meta.physical_cores) {
        throw 'Invalid protocol counts or worker configuration'
    }
    $plan = @(Get-ComparisonPlan $Meta.cuda $Meta.smoke)
    if ((ConvertTo-Json $plan -Compress -Depth 6) -cne (ConvertTo-Json $Meta.plan -Compress -Depth 6)) {
        throw 'Recorded plan differs from protocol version 3'
    }
    $rounds = if ($BeforeTiming) { 0 } else { $Meta.rounds }
    $missing = [hashtable]::new([StringComparer]::Ordinal)
    foreach ($row in $Unavailable) {
        $key = "$($row.case)/$($row.config)/$($row.round)"
        if ($row.variant -cne 'compiled' -or $row.side -cne 'pytorch' -or [string]::IsNullOrWhiteSpace($row.reason) -or
            $row.phase -cne $(if ($row.round -eq '0') { 'check' } else { 'time' }) -or $missing.ContainsKey($key)) {
            throw "Invalid unavailable record $key"
        }
        $missing[$key] = $true
    }
    $expectedChecks = [hashtable]::new([StringComparer]::Ordinal)
    $expectedWindows = [hashtable]::new([StringComparer]::Ordinal)
    $expectedActivity = [hashtable]::new([StringComparer]::Ordinal)
    foreach ($job in $plan) {
        $id = "$($job.case)/$($job.config)"
        $skip = $missing.ContainsKey("$id/0")
        foreach ($round in 0..$rounds) {
            $key = "$id/$round"
            if ($skip -and 'compiled' -in $job.pytorch) {
                if (!$missing.ContainsKey($key)) { throw "Partial compiled availability $key" }
                $missing.Remove($key)
            }
            foreach ($what in $job.checks) {
                if ($skip -and $what -like 'pytorch:compiled*') { continue }
                $expectedChecks["$key/$what"] = $true
            }
            if ($round -eq 0) { continue }
            foreach ($side in 'bloodtorch','pytorch') {
                if ($job.device -eq 'cuda') { $expectedActivity["$key/$side"] = 0 }
                foreach ($variant in $job.$side) {
                    if ($skip -and $variant -eq 'compiled') { continue }
                    for ($i=0; $i -lt $Meta.warmup_windows + $Meta.sample_windows; $i++) {
                        $phase = if ($i -lt $Meta.warmup_windows) { 'warmup' } else { 'sample' }
                        $expectedWindows["$key/$side/$variant/$phase/$i"] = $job.reps
                    }
                }
            }
        }
    }
    if ($missing.Count) { throw "Unexpected unavailable variant $($missing.Keys | Select-Object -First 1)" }
    foreach ($row in $Checks) {
        $key = "$($row.case)/$($row.config)/$($row.round)/$($row.side):$($row.what)"
        if (!$expectedChecks.ContainsKey($key) -or $row.result -cne 'pass' -or
            [string]::IsNullOrWhiteSpace($row.value) -or [string]::IsNullOrWhiteSpace($row.bound) -or
            ![double]::IsFinite([double]$row.value) -or ![double]::IsFinite([double]$row.bound) -or
            $row.phase -cne $(if ($row.round -eq '0') { 'check' } else { 'time' })) { throw "Unexpected, duplicate or failed check $key" }
        $value = [double]$row.value
        $bound = [double]$row.bound
        # Clipping is a lower bound. Other checks record a nonnegative difference
        # and its upper bound, already scaled to the reference for relative errors.
        $valid = if ($row.what -like '*.clipping_active') {
            $bound -eq 1 -and $value -gt 1
        } else {
            $fixed = if ($row.what -match '\.(loss0|gradient_per_parameter_max_ratio)$') { 1e-4 }
                elseif ($row.what -match '\.loss[123]$') { 1e-3 }
                elseif ($row.what -match '(result_vs_bloodtorch|_vs_library)$' -and $row.case -notlike 'cuda_*_sum_axis0') { 0 }
            $value -ge 0 -and $value -le $bound -and ($null -eq $fixed -or $bound -eq $fixed)
        }
        if (!$valid) { throw "Check contradicts its bound $key" }
        $expectedChecks.Remove($key)
    }
    if ($expectedChecks.Count) { throw "Missing planned check $($expectedChecks.Keys | Select-Object -First 1)" }
    foreach ($row in $Windows) {
        $key = "$($row.case)/$($row.config)/$($row.round)/$($row.side)/$($row.variant)/$($row.phase)/$($row.window)"
        if (!$expectedWindows.ContainsKey($key) -or "$($row.reps)" -ne "$($expectedWindows[$key])" -or
            "$($row.ns)" -notmatch '^[1-9][0-9]*$' -or [double]$row.ns_per_call -ne [math]::Round([long]$row.ns/[long]$row.reps,1)) {
            throw "Unexpected, duplicate or invalid window $key"
        }
        $expectedWindows.Remove($key)
    }
    if ($expectedWindows.Count) { throw "Missing planned variant window $($expectedWindows.Keys | Select-Object -First 1)" }
    foreach ($row in $Activity) {
        $key = "$($row.case)/device/$($row.round)/$($row.side)"
        if (!$expectedActivity.ContainsKey($key) -or "$($row.utilization_pct)" -notmatch '^(100|[1-9]?[0-9])$' -or
            "$($row.sm_mhz)" -notmatch '^[1-9][0-9]*$' -or !$row.timestamp) { throw "Invalid GPU activity $key" }
        $null = [datetime]::ParseExact($row.timestamp,'yyyy/MM/dd HH:mm:ss.fff',[cultureinfo]::InvariantCulture)
        $expectedActivity[$key]++
    }
    foreach ($key in $expectedActivity.Keys) {
        if (!$expectedActivity[$key]) { throw "Missing GPU activity $key" }
    }
}

function Get-RoundSpread($Rows) {
    $medians = foreach ($round in $Rows | Group-Object round) {
        # Reported ns_per_call is rounded to one decimal. Use the original windows here.
        $times = @($round.Group | ForEach-Object { [decimal]$_.ns/[decimal]$_.reps } | Sort-Object)
        $mid = [int][math]::Floor($times.Count/2)
        if ($times.Count % 2) { $times[$mid] } else { ($times[$mid-1]+$times[$mid])/2 }
    }
    $sorted = @($medians | Sort-Object)
    $sorted[-1]/$sorted[0]
}

function Get-SpreadNote([string]$Side, [decimal]$Spread) {
    if ($Spread -gt 1.6d) { "$Side round spread >1.6x" }
}
