#Requires -Version 7.4
# BTP2 (btp2.blood, docs/btp2.md): generate a file, load it by path in bounded memory, refuse each broken variant with its own
# typed error, and open it in the CPU worker. It also checks that the root package needs no file access under the Scheduler grant
# and runs btp2_tests.blood and runtime/btp2_file_tests.blood. Default is a small shape (2 layers, width 128, 200 positions), which runs in CI after
# the CPU worker build. -Xl generates the GPT-2 XL shape (48 layers, width 1,600, 25 heads of 64, 1,024 positions, 50,257 tokens,
# about 6.23 GB), loads it, records the peak, refuses two one-byte edits of it and deletes it. Hold the bigmem lock for -Xl and
# have 7 GB of free disk and 9 GB of free memory. Output goes to a new folder in runs/; -Xl leaves result.json there.
# The memory bound checked is stated once, here and in docs/btp2.md: peak RSS after the load is at most
#   (peak RSS before the load) + 4*parameters (the buffer, with its 128 position rows) + 4*positions*width (the position table)
#   + 1 MiB (one chunk) + 64 MiB (merge table, tokenizer, allocator and stack).
# A refusal must stay under 64 MiB beyond the process baseline: it comes before any allocation.
param([switch]$Xl)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB,$env:BLOOD_GIT
$dir = (New-Item -ItemType Directory -Path "$root/runs/btp2-$([guid]::NewGuid().ToString('n'))").FullName
Write-Host "Results in runs/$(Split-Path $dir -Leaf)"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
'Package { name: "btp2_check", entry: "btp2_check.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [] }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
Copy-Item "$root/runtime/btp2_file.blood" "$dir/lib"
Copy-Item "$PSScriptRoot/btp2.blood.txt" "$dir/app/main.blood"
# A consumer that installs the root modules alone from a Git URL with only the Scheduler grant, as CI's consumer check does. A
# path dependency in a workspace does not enforce the grant, so the library is committed to a local repository and added by URL.
$plain = "$dir/plain"
New-Item -ItemType Directory -Path "$plain/lib","$plain/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$plain/lib"
git -C "$plain/lib" init -q
git -C "$plain/lib" add -A
git -C "$plain/lib" -c user.name=check -c user.email=check@example.invalid commit -q -m lib
$env:BLOOD_GIT = (Get-Command git).Source
$rev = git -C "$plain/lib" rev-parse HEAD
'Package { name: "plain", entry: "plain.main" }' | Set-Content "$plain/app/package.blood" -Encoding ascii
"namespace plain`n`npub fn main() -> u8 { if bloodtorch.BTP2_CHUNK == 0 { 1 } else { 0 } }`n" | Set-Content "$plain/app/main.blood" -Encoding ascii
# The same root modules, the file module and the BTP2 tests in one package, for blood test.
$suite = "$dir/suite"
New-Item -ItemType Directory -Path $suite | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination $suite
Copy-Item "$root/btp2_tests.blood","$root/runtime/btp2_file.blood","$root/runtime/btp2_file_tests.blood" $suite
$shape = if ($Xl) { @{layers=48;width=1600;head=64;merges=50000;positions=1024} } else { @{layers=2;width=128;head=64;merges=300;positions=200} }
$identity = [uint64]1311768467294899695
$MiB = 1MB
$meta = [ordered]@{
    revision = git -C $root rev-parse HEAD
    dirty = [bool](git -C $root status --porcelain)
    started_utc = [datetime]::UtcNow.ToString('o')
    blood = ((& "$root/.tools/bin/blood.exe" --version) -join ' ')
    shape = ($shape.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ','
    program_sha256 = (Get-FileHash "$PSScriptRoot/btp2.blood.txt").Hash
    model_sha256 = (Get-FileHash "$root/btp2.blood").Hash
    file_module_sha256 = (Get-FileHash "$root/runtime/btp2_file.blood").Hash
    chunk_bytes = 1048576
}
function Invoke-Program([string[]]$Arguments, [int]$Code = 0) {
    $out = @(& "$dir/btp2.exe" @Arguments)
    if ($LASTEXITCODE -ne $Code) { throw "btp2 $($Arguments[0]) exited $LASTEXITCODE, expected $Code : $($out -join '; ')" }
    if ($out.Count -ne 1) { throw "btp2 $($Arguments[0]) printed $($out.Count) lines: $($out -join '; ')" }
    $out[0] -split ','
}
function Assert-Refused([string]$Path, [string]$Variant, [uint64]$Limit, [uint64]$Id = $identity) {
    $f = Invoke-Program @('load',$Path,"$Id","$Limit") 3
    if ($f[0] -ne 'refused' -or $f[1] -ne $Variant) { throw "Expected $Variant for $Path, got $($f -join ',')" }
    [uint64]$f[2]
}
function Copy-Edited([string]$From, [string]$To, [scriptblock]$Edit) {
    $bytes = [IO.File]::ReadAllBytes($From)
    $bytes = & $Edit $bytes
    [IO.File]::WriteAllBytes($To,[byte[]]$bytes)
}
Push-Location $dir
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    # The root package must check with only the Scheduler grant: file access lives in runtime/btp2_file.blood.
    Push-Location "$plain/app"
    try {
        $restricted = $env:Path
        # Git needs the full path to clone from a file URL.
        $env:Path = "$root/.tools/bin;$($old[0])"
        $added = @(blood pkg add "file:///$("$plain/lib" -replace '\\','/')" --rev $rev --name bloodtorch --caps Scheduler 2>&1)
        $env:Path = $restricted
        if ($LASTEXITCODE) { throw "Could not add the root package by URL: $($added -join '; ')" }
        $refused = @(blood check 2>&1)
        if ($LASTEXITCODE) { throw "The root package does not check with only the Scheduler grant: $($refused -join '; ')" }
    } finally { Pop-Location }
    # The BTP2 tests: the byte-level ones and those that write and read files in memory.
    Push-Location $suite
    try { $tests = @(blood test); if ($LASTEXITCODE) { throw "BTP2 tests failed: $($tests -join '; ')" } } finally { Pop-Location }
    Write-Host ($tests | Select-Object -Last 3 | Out-String).Trim()
    blood build btp2_check.main --release -o btp2.exe | Out-Null
    if ($LASTEXITCODE) { throw 'Build failed' }
    $env:Path = $old[0]
    $file = "$dir/base.btp2"
    $g = $shape
    # The parameters by hand, apart from the library: embedding, blocks, final norm, then the position rows.
    $w = [uint64]$g.width
    $vocab = [uint64](257+$g.merges)
    $body = $vocab*$w + [uint64]$g.layers*(12*$w*$w+13*$w) + 2*$w
    $values = $body + [uint64]$g.positions*$w
    $length = 56 + 8*[uint64]$g.merges + 4*$values
    $count = $body + 128*$w
    $made = Invoke-Program @('gen',$file,$g.layers,$g.width,$g.head,$g.merges,$g.positions,"$identity")
    if ($made[0] -ne 'gen' -or [uint64]$made[1] -ne $values -or [uint64]$made[2] -ne $length -or (Get-Item $file).Length -ne $length) {
        throw "Generated file disagrees with the shape: $($made -join ',') against $values values and $length bytes"
    }
    $hash = if ($Xl) { 'skipped (6 GB)' } else { (Get-FileHash $file).Hash }
    $load = Invoke-Program @('load',$file,"$identity","$length")
    if ($load[0] -ne 'load' -or $load[1] -ne $values -or $load[2] -ne $g.positions -or $load[3] -ne $made[3]) {
        throw "Loaded values differ from the generated ones: $($load -join ',') against checksum $($made[3])"
    }
    $before = [uint64]$load[5]; $after = [uint64]$load[6]
    $bound = $before + 4*$count + 4*[uint64]$g.positions*$w + 1*$MiB + 64*$MiB
    if ([uint64]$load[7] -ne 4*$count -or $after -gt $bound) { throw "Peak $after bytes exceeds the bound $bound (parameters $(4*$count))" }
    Write-Host "Loaded $values values, peak RSS $after bytes (before $before, bound $bound, parameter buffer $(4*$count))"
    # Each refusal comes from one edit of the valid file, with the control above as the valid case.
    # A wrong tokenizer identity and a limit below the declared length, on the unedited file.
    $refusals = @{}
    $refusals.Tokenizer = Assert-Refused $file 'Tokenizer' $length ($identity-1)
    $refusals.Limit = Assert-Refused $file 'Oversized' ($length-1)
    if ($Xl) {
        $fs = [IO.File]::Open($file,'Open','ReadWrite','ReadWrite')
        try {
            $fs.SetLength($length+1)
            $refusals.Oversized = Assert-Refused $file 'Oversized' ($length+1)
            $fs.SetLength($length-1)
            $refusals.Truncated = Assert-Refused $file 'Truncated' $length
        } finally { $fs.Dispose() }
    } else {
        $cases = [ordered]@{
            Truncated = @{ edit = { param($b) $b[0..($b.Length-2)] } }
            Oversized = @{ edit = { param($b) $b + [byte]0 } }
            Version = @{ edit = { param($b) $b[3] = 0x33; $b } }
            VersionBtp1 = @{ edit = { param($b) $b[3] = 0x31; $b }; variant = 'Version' }
            Format = @{ edit = { param($b) $b[0] = 0x58; $b } }
            Dtype = @{ edit = { param($b) $b[28] = 2; $b } }
            Shape = @{ edit = { param($b) $b[12] = 7; $b } }
            SizeValues = @{ edit = { param($b) $b[40] = $b[40]+1; $b }; variant = 'Size' }
            SizeLength = @{ edit = { param($b) $b[48] = $b[48]+1; $b }; variant = 'Size' }
            Merges = @{ edit = { param($b) $b[56] = 0xff; $b[57] = 0xff; $b }  }
        }
        foreach ($name in $cases.Keys) {
            $variant = if ($cases[$name].variant) { $cases[$name].variant } else { $name }
            $path = "$dir/$name.btp2"
            Copy-Edited $file $path $cases[$name].edit
            $refusals[$name] = Assert-Refused $path $variant ($length+16)
            Remove-Item $path
        }
    }
    foreach ($k in $refusals.Keys) { if ($refusals[$k] -gt $before+64*$MiB) { throw "Refusal $k peaked at $($refusals[$k]) bytes, above the baseline $before plus 64 MiB" } }
    # BTP1 readers refuse BTP2 at offset 0 (the magic).
    if ($Xl) { $oldReader = 'not run (6 GB)' } else {
        $o = Invoke-Program @('old',$file)
        if ($o[0] -ne 'old' -or $o[1] -ne '0') { throw "The BTP1 reader did not refuse the magic: $($o -join ',')" }
        $oldReader = 'refused at offset 0'
    }
    if (!$Xl) {
        # The CPU worker opens a BTP2 file of 128 rows and answers as it does for the same BTP1 weights.
        . "$root/verify/worker-fixture.ps1"
        $width = 8
        $norm = 257*$width + 12*$width*$width + 13*$width
        $weights = [single[]]::new($norm + 2*$width + 128*$width)
        $weights[65*$width] = 1
        $weights[$norm] = 1
        $weights[$norm+2*$width+$width] = 1
        $common = [uint32[]](1,$width,$width,[BitConverter]::SingleToUInt32Bits(1e-5),0)
        $one = [byte[]]::new(24+4*$weights.Length)
        [Buffer]::BlockCopy([uint32[]](@(0x31505442)+$common),0,$one,0,24)
        [Buffer]::BlockCopy($weights,0,$one,24,4*$weights.Length)
        $two = [byte[]]::new(56+4*$weights.Length)
        [Buffer]::BlockCopy([uint32[]](@(0x32505442)+$common+@(128,1)),0,$two,0,32)
        [Buffer]::BlockCopy([uint64[]]($identity,$weights.Length,$two.Length),0,$two,32,24)
        [Buffer]::BlockCopy($weights,0,$two,56,4*$weights.Length)
        [IO.File]::WriteAllBytes("$dir/w1.btp",$one)
        [IO.File]::WriteAllBytes("$dir/w2.btp2",$two)
        $ask = @{op='logits';ids=@(66,66)}
        $a = Invoke-WorkerFixture @(@{base="$dir/w1.btp";docs=@()},$ask)
        $b = Invoke-WorkerFixture @(@{base="$dir/w2.btp2";docs=@();tokenizer_identity=$identity},$ask)
        if (($a[1].logits -join ',') -ne ($b[1].logits -join ',') -or $b[1].logits.Count -ne 257 -or $b[0].config.position -ne 'absolute') { throw 'The worker answers differently for BTP2 and BTP1' }
        # Wrong or missing tokenizer identity: the worker refuses the open.
        $null = Invoke-WorkerFixture @(@{base="$dir/w2.btp2";docs=@();tokenizer_identity=$identity-1}) 'std.Malformed'
        $null = Invoke-WorkerFixture @(@{base="$dir/w2.btp2";docs=@()}) 'std.json.Bad'
        $null = Invoke-WorkerFixture @(@{base="$dir/w2.btp2";docs=@();tokenizer_identity=0}) 'std.Malformed'
        # A BTP1 base needs no identity, as before.
        $null = Invoke-WorkerFixture @(@{base="$dir/w1.btp";docs=@()},$ask)
        $worker = 'same logits as BTP1; wrong, missing and zero identity refused'
    } else { $worker = 'not run' }
    $meta.finished_utc = [datetime]::UtcNow.ToString('o')
    $meta.file_bytes = $length
    $meta.file_sha256 = $hash
    $meta.values = $values
    $meta.parameter_bytes = 4*$count
    $meta.position_bytes = 4*[uint64]$g.positions*$w
    $meta.peak_rss_before = $before
    $meta.peak_rss_after = $after
    $meta.peak_rss_bound = $bound
    $meta.load_seconds = [double]::Parse($load[4],[Globalization.CultureInfo]::InvariantCulture)
    $meta.refusal_peak_rss = $refusals
    $meta.old_reader = $oldReader
    $meta.worker = $worker
    $meta | ConvertTo-Json -Depth 4 | Set-Content "$dir/result.json"
    if ($Xl) { Remove-Item -LiteralPath $file; if (Test-Path $file) { throw 'Could not delete the generated file' } }
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB,$env:BLOOD_GIT = $old
}
Write-Output "BTP2 $($meta.shape): generated, loaded by path within the stated memory bound, refused each broken variant with its own error, BTP1 readers refuse BTP2 ($oldReader), worker: $worker"
exit 0
