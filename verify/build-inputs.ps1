#Requires -Version 7.4
# Exercise the actual build and archive checks in a fresh, local fixture. No remote or GPU.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path $PSScriptRoot
$dir = (New-Item -ItemType Directory "$root/runs/build-inputs-$([guid]::NewGuid())").FullName
Write-Host "Fixture in runs/$(Split-Path $dir -Leaf)"
New-Item -ItemType Directory "$dir/scripts","$dir/verify","$dir/runs/nested" | Out-Null
Copy-Item "$root/build.ps1" $dir
Copy-Item "$root/scripts/windows.ps1" "$dir/scripts"
Copy-Item "$PSScriptRoot/candidate.ps1" "$dir/verify"
'Workspace { members: ["."] }' | Set-Content "$dir/workspace.blood"
'Package { name: "probe" }' | Set-Content "$dir/package.blood"
'namespace probe
test "discovered" { assert true }' | Set-Content "$dir/probe_tests.blood"
$bad = 'namespace probe
fn invalid() -> bool { 1.0 }'
$bad | Set-Content "$dir/runs/nested/invalid.blood"

function Invoke-ProbeBuild {
    & pwsh -NoProfile -File "$dir/build.ps1" -Tools "$root/.tools" -CheckOnly
    if ($LASTEXITCODE) { throw 'Scratch source leaked into the root check' }
}
Invoke-ProbeBuild
$marker = 'Package { name: "existing" }'
$marker | Set-Content "$dir/runs/package.blood" -NoNewline
Invoke-ProbeBuild
if ((Get-Content "$dir/runs/package.blood" -Raw) -cne $marker) { throw 'Changed an existing manifest' }
$bad | Set-Content "$dir/invalid.blood"
$output = (& pwsh -NoProfile -File "$dir/build.ps1" -Tools "$root/.tools" -CheckOnly 2>&1 | Out-String)
if ($LASTEXITCODE -ne 1 -or $output -notmatch 'rejected type_mismatch' -or $output -notmatch 'probe.invalid') {
    throw "Expected a type error in the root source. $output"
}
Write-Host 'The root build ignored scratch, preserved a manifest and refused the same error at the root'

# Only the synthetic text files enter this local archive. A valid file sorts before the invalid one.
$PSNativeCommandUseErrorActionPreference = $true
git -C $dir init --quiet
'€ µ' | Set-Content "$dir/valid.md" -Encoding utf8BOM
[IO.File]::WriteAllBytes("$dir/wrong.md",[byte[]](0x41,0xb5))
git -C $dir add -- valid.md wrong.md
git -C $dir -c user.name=Fixture -c user.email=fixture@example.invalid commit -q -m 'Exercise the archive decoder (#103)'
$PSNativeCommandUseErrorActionPreference = $false
$output = (& pwsh -NoProfile -File "$dir/verify/candidate.ps1" 2>&1 | Out-String)
if ($LASTEXITCODE -ne 1 -or $output -notmatch 'Invalid UTF-8 in wrong.md') { throw "Wrong encoding diagnostic. $output" }
Write-Host 'The archive accepted valid UTF-8 with a BOM and rejected a lone 0xB5 byte by path'
exit 0
