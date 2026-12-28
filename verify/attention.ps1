#Requires -Version 7.4
# Compare one explicit training window with scoring exactly the same
# document, including its leading and trailing document markers.
param([switch]$Gpu)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
$device = if ($Gpu) { 'cuda' } else { 'cpu' }
$old = $env:Path
try {
    if ($Gpu) {
        $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$root/.tools/cu13" }
        $env:Path = "$cuda\bin\x86_64;$cuda\bin;$old"
    }
    foreach ($t in 128,256,512,1024,2048,4096,544) {
        $doc = ('The blue kite rose. '*220).Substring(0,$t-1)
        $window = @(256)+@([Text.Encoding]::ASCII.GetBytes($doc))+@(256)
        $open = @{size='1x32';seed=42;docs=@();context=$t;workers=1}
        if ($t -ne 4096) { $open.rows = 1 }
        $requests = @(
            $open
            @{op='plan';teacher=$true}
            @{op='context';context=4097}
            @{op='context';context=129}
            @{op='context';context=4096;rows=17}
            @{op='score';docs=@($doc)}
            @{op='step';windows=$window;rate=0.003}
            @{op='score';docs=@($doc)}
        )
        if ($t -eq 544) {
            $teacher = "$root/runs/attention-$([guid]::NewGuid()).bt"
            $requests += @(
                @{op='xray';prompt=$doc}
                @{op='save';path=$teacher;versioned=$true}
                @{op='teacher';path=$teacher;docs=@($doc*3)}
            )
            $open.docs = @($doc*3)
            $requests += @{op='fit';steps=4;rate=0.002}
        }
        $lines = $requests | ForEach-Object { ConvertTo-Json -Compress -InputObject $_ }
        $r = @((@($lines)+'quit') | & "$root/runs/bloodtorch-$device.exe" | ConvertFrom-Json)
        if ($r.Count -ne $requests.Count -or $r[0].targets -ne $t -or $r[0].rows -ne 1 -or
            $r[1].context -ne $t -or !$r[1].cuda.supported -or $r[1].cuda.teacher -le 0 -or
            $r[2].error -ne 'unsupported_context' -or $r[3].error -ne 'unsupported_context' -or
            $r[4].error -ne 'unsupported_rows' -or $r[6].step -ne 1 -or $r[6].targets -ne $t -or
            $r[6].rows.Count -ne 1 -or $r[6].context -ne $t -or $r[6].loss -le 0 -or
            ![double]::IsFinite($r[6].loss)) { throw "Context refusal or training failed at $t" }
        foreach ($s in $r[5],$r[7]) {
            if ($s.context -ne $t -or $s.windows -ne 1 -or $s.tokens -ne $t -or $s.bytes -ne ($t-1) -or
                $s.bits -le 0 -or ![double]::IsFinite($s.bits)) { throw "Not one full evaluation window at $t" }
        }
        if ($t -eq 544 -and ($r[8].looks.Count -ne $t -or
            [math]::Abs(($r[8].looks | Measure-Object -Sum).Sum-1) -ge 0.00001 -or
            $r[11].steps -ne 4 -or ![double]::IsFinite($r[11].loss))) { throw 'Inspection or teacher replay failed' }
        $before = $r[5].bits*[math]::Log(2)*($t-1)/$t
        $after = $r[7].bits*[math]::Log(2)*($t-1)/$t
        if ([math]::Abs($before-$r[6].loss) -ge 0.0001 -or $after -ge $before) {
            throw "Single-window score does not match training or improve at $t"
        }
        [pscustomobject]@{device=$device;size='1x32';vocab=257;dtype='fp32';context=$t;rows=1;
            windows=$r[5].windows;targets=$r[6].targets;train_nats_target=$r[6].loss;
            score_before=$before;score_after=$after;cuda_planned_attention_bytes=$r[1].cuda.attention}
    }
} finally { $env:Path=$old }
