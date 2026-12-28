# Exercise the public worker protocol using a fresh checkpoint on every run.
param([switch]$PassThru)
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
        (ConvertTo-Json -Compress -InputObject @{op='save';path="$path.before";resume=$true})
        (ConvertTo-Json -Compress -InputObject @{op='restore';path=$path})
        $step
        (ConvertTo-Json -Compress -InputObject @{op='save';path="$path.after";resume=$true})
        'quit'
    )
    $replies = @($requests | & "$root/runs/bloodtorch-cpu.exe" | ConvertFrom-Json)
    if ($LASTEXITCODE -or $replies.Count -ne 8 -or !$replies[0].memory -or
        $replies[0].vocab -ne 265 -or ($replies.step -join ',') -ne '0,1,1,2,2,1,2,2' -or
        ![double]::IsFinite($replies[6].loss) -or $replies[6].loss -le 0 -or
        $replies[3].loss -ne $replies[6].loss) { throw 'CPU checkpoint replay failed' }
    $before = (Get-FileHash -LiteralPath "$path.before").Hash
    $after = (Get-FileHash -LiteralPath "$path.after").Hash
    if ($before -ne $after) { throw 'CPU step 2 snapshot changed after restore' }
    if ($PassThru) {
        [pscustomobject]@{
            seed=42; workers=8; memory=$true; merges=8; rate=0.002
            train_sha256=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($docs[0])))
            step1_loss=$replies[1].loss; step2_loss=$replies[3].loss; replay_loss=$replies[6].loss
            step2_sha256=$before; replay_sha256=$after
        }
    } else {
        Write-Output "Step 2 loss before and after restore: $($replies[6].loss)"
    }
} finally {
    foreach ($file in $path,"$path.before","$path.after") {
        if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
    }
}
