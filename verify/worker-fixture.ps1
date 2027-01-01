# Shared by the CPU protocol checks. A fatal request must be last. A fatal opening request still gets one open_failed reply.
function Invoke-WorkerFixture([object[]]$Requests, [string]$Failure, [hashtable]$ErrorsAt = @{}) {
    # Check the exit code explicitly, including expected fatal requests.
    $PSNativeCommandUseErrorActionPreference = $false
    $lines = foreach ($request in $Requests) { ConvertTo-Json -InputObject $request -Depth 12 -Compress }
    $stderr = "$PSScriptRoot/../runs/$([guid]::NewGuid()).stderr"
    try {
        $output = @((@($lines)+'quit') | & "$PSScriptRoot/../runs/bloodtorch-cpu.exe" 2> $stderr)
        $code = $LASTEXITCODE
        $message = Get-Content -LiteralPath $stderr -Raw
    } finally {
        if (Test-Path -LiteralPath $stderr) { Remove-Item -LiteralPath $stderr }
    }
    $expected = $Requests.Count
    if ($Failure) {
        $opening = $Requests.Count -eq 1
        if (!$opening) { $expected-- }
        if ($code -ne 1 -or $message -notlike "*blood failure: $Failure*") {
            throw "Expected $Failure on $($Requests[-1].op), got exit $code $message"
        }
    } elseif ($code) { throw "Worker exited $code $message" }
    if ($output.Count -ne $expected) { throw "Expected $expected replies, got $($output.Count)" }
    for ($i=0; $i -lt $output.Count; $i++) {
        $reply = ConvertFrom-Json -InputObject $output[$i] -NoEnumerate
        if ($Failure -and $opening) {
            if ($reply.error -cne 'open_failed') { throw "Expected open_failed, got $($output[$i])" }
            ,$reply
            continue
        }
        if ($null -eq $reply -or ($i -eq 0 -and $reply.device -ne 'cpu')) { throw "Invalid reply $i" }
        if ($reply.error -cne $ErrorsAt[$i]) {
            throw "Unexpected reply $i $($output[$i])"
        }
        ,$reply
    }
}
