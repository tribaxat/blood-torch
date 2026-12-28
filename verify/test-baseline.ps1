#Requires -Version 7.4
# Mutate disposable copies only. No GPU, compiler or training required.
param([string]$Directory = "$PSScriptRoot/../benchmarks/v0.3.1")
$ErrorActionPreference = 'Stop'
$check = "$PSScriptRoot/check-baseline.ps1"
& $check -Directory $Directory
$temp = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) "baseline-$([guid]::NewGuid())")
function Assert-Rejected([string]$Reason) {
    try { & $check -Directory $temp.FullName | Out-Null }
    catch {
        if ($_.Exception.Message -notlike "$Reason*") { throw }
        Write-Output "Rejected $Reason"
        return
    }
    throw "Accepted invalid baseline ($Reason)"
}
try {
    $gpu = (Get-Content -Raw "$Directory/manifest.json" | ConvertFrom-Json).cuda_requested
    $files = @('manifest.json','cpu.log','resume.json','workers.csv')
    if ($gpu) { $files += 'cuda.log','standalone.csv' }
    foreach ($file in $files) {
        Copy-Item -LiteralPath "$Directory/$file" -Destination $temp.FullName
    }
    $replay = Get-Content -Raw "$Directory/resume.json" | ConvertFrom-Json
    $replay.replay_sha256 = '0'*64
    $replay | ConvertTo-Json | Set-Content "$($temp.FullName)/resume.json"
    Assert-Rejected 'CPU resume mismatch'
    Copy-Item "$Directory/resume.json" $temp.FullName -Force

    $workers = Import-Csv "$Directory/workers.csv"
    $target = Join-Path $temp.FullName workers.csv
    $workers | Where-Object round -ne 2 | Export-Csv $target
    Assert-Rejected 'Missing worker round'
    $workers[0].round = '2'
    $workers | Export-Csv $target
    Assert-Rejected 'Invalid worker rounds'
    $workers[0].round = '1'
    $score = $workers[0].held_out_bits_per_byte
    $workers[0].held_out_bits_per_byte = '3.13'
    $workers | Export-Csv $target
    Assert-Rejected 'Worker timing or quality failed'
    $workers[0].held_out_bits_per_byte = $score
    $workers[0].train_sha256 = '0'*64
    $workers | Export-Csv $target
    Assert-Rejected 'Worker fixture mismatch'
    if (!$gpu) { return }
    Copy-Item "$Directory/workers.csv" $target -Force

    $windows = Import-Csv "$Directory/standalone.csv"
    $target = Join-Path $temp.FullName standalone.csv
    $windows | Select-Object -SkipLast 1 | Export-Csv $target
    Assert-Rejected 'Incomplete standalone series'
    $ms = $windows[0].ms_per_step
    $windows[0].ms_per_step = 'NaN'
    $windows | Export-Csv $target
    Assert-Rejected 'Invalid measurement'
    $windows[0].ms_per_step = $ms
    $windows[0].fixture_sha256 = '0'*64
    $windows | Export-Csv $target
    Assert-Rejected 'Standalone fixture mismatch'
} finally {
    if ($temp.Parent.FullName -eq (Get-Item -LiteralPath ([IO.Path]::GetTempPath())).FullName.TrimEnd('\') -and
        $temp.Name -match '^baseline-[a-f0-9-]{36}$') {
        Remove-Item -LiteralPath $temp.FullName -Recurse -Force
    }
}
