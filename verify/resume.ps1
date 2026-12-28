# Exercise the public worker protocol using a fresh checkpoint on every run.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$path = Join-Path $root "runs/restore-$([guid]::NewGuid().ToString('N')).btr"
$docs = @('The red kite is over the hill. Mia picks it up and walks home. ' * 16)
$step = '{"op":"step","rate":0.002}'
try {
    $requests = @(
        (ConvertTo-Json -Compress -InputObject @{docs=$docs;seed=42;memory=$true;merges=8})
        $step
        (ConvertTo-Json -Compress -InputObject @{op='save';path=$path;resume=$true})
        $step
        (ConvertTo-Json -Compress -InputObject @{op='restore';path=$path})
        $step
        'quit'
    )
    $replies = @($requests | & "$root/runs/bloodtorch-cpu.exe" | ConvertFrom-Json)
    if ($LASTEXITCODE -or $replies.Count -ne 6 -or !$replies[0].memory -or
        $replies[0].vocab -ne 265 -or $replies[3].step -ne 2 -or $replies[4].step -ne 1 -or
        $replies[5].step -ne 2 -or $replies[5].loss -le 0 -or
        $replies[3].loss -ne $replies[5].loss) { throw 'CPU checkpoint replay failed' }
    Write-Output "Step 2 loss before and after restore: $($replies[5].loss)"
} finally {
    if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path }
}
