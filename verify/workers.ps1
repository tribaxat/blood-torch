#Requires -Version 7.4
# Run after runtime/build.ps1, also with -Gpu for the optional CUDA trial.
param([switch]$Gpu, [string]$Bin = "$PSScriptRoot\..\runs")
$ErrorActionPreference = 'Stop'
$docs = @('The red kite is over the hill. Mia picks it up and walks home. ' * 64)
$validation = 'Mia walks over the hill. The red kite is home.'
$score = ConvertTo-Json -Compress -InputObject @{op='score';docs=@($validation)}
$step = '{"op":"step","rate":0.002}'
$cases = @(1,4,8)
if ($Gpu) { $cases += 0 }
function Get-TextDigest([string]$Value) {
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($Value)))
}
for ($round = 0; $round -lt 3; $round++) {
    for ($slot = 0; $slot -lt $cases.Count; $slot++) {
        $groups = $cases[($slot + $round) % $cases.Count]
        $device = if ($groups) { 'cpu' } else { 'cuda' }
        $config = @{size='small';context=128;seed=42;docs=$docs;workers=[Math]::Max(1,$groups)}
        $start = [Diagnostics.ProcessStartInfo]::new((Resolve-Path "$Bin/bloodtorch-$device.exe").Path)
        $start.UseShellExecute = $false
        $start.CreateNoWindow = $true
        $start.RedirectStandardInput = $true
        $start.RedirectStandardOutput = $true
        if (!$groups) {
            $cuda = if ($env:BLOODTORCH_CUDA) { $env:BLOODTORCH_CUDA } else { "$PSScriptRoot\..\.tools\cu13" }
            $start.Environment['PATH'] = "$cuda\bin\x86_64;$cuda\bin;$env:PATH"
        }
        $proc = [Diagnostics.Process]::Start($start)
        try {
            $proc.StandardInput.WriteLine(($config | ConvertTo-Json -Compress))
            $info = $proc.StandardOutput.ReadLine() | ConvertFrom-Json
            if (!$info.device -or (($info.device -eq 'cpu') -ne ($device -eq 'cpu')) -or
                $info.params -ne 116544 -or $info.width -ne 64 -or $info.vocab -ne 257 -or
                $info.memory -ne $false -or $info.step -ne 0) { throw "Unexpected worker $info" }
            $lines = [string[]]::new(30)
            for ($i = 0; $i -lt 5; $i++) {
                $proc.StandardInput.WriteLine($step)
                $lines[$i] = $proc.StandardOutput.ReadLine()
            }
            $timer = [Diagnostics.Stopwatch]::StartNew()
            for ($i = 0; $i -lt 25; $i++) {
                $proc.StandardInput.WriteLine($step)
                $lines[$i+5] = $proc.StandardOutput.ReadLine()
            }
            $timer.Stop()
            # Keep parsing and all assertions outside the round-trip timer.
            for ($i = 0; $i -lt $lines.Count; $i++) {
                $result = $lines[$i] | ConvertFrom-Json
                if ($result.step -ne ($i+1) -or $result.rows.Count -ne 16 -or
                    ![double]::IsFinite($result.loss) -or $result.loss -le 0) {
                    throw "Invalid $device reply at update $($i+1)"
                }
            }
            $proc.StandardInput.WriteLine($score)
            $heldOut = $proc.StandardOutput.ReadLine() | ConvertFrom-Json
            $proc.StandardInput.WriteLine('quit')
            if (!$proc.WaitForExit(15000) -or $proc.ExitCode -ne 0 -or $result.step -ne 30 -or
                ![double]::IsFinite($result.loss) -or $result.loss -le 0 -or
                ![double]::IsFinite($heldOut.bits) -or $heldOut.bits -le 0) { throw 'Incomplete run' }
            [pscustomobject]@{
                round=$round+1; device=$info.device; cpu_groups=$groups
                milliseconds=$timer.Elapsed.TotalMilliseconds
                targets_per_second=[math]::Round(25*2048/$timer.Elapsed.TotalSeconds)
                last_batch_loss=$result.loss; held_out_bits_per_byte=$heldOut.bits
                train_sha256=Get-TextDigest $docs[0]
                held_out_sha256=Get-TextDigest $validation
            }
        } finally {
            if (!$proc.HasExited) { $proc.Kill($true) }
            $proc.Dispose()
        }
    }
}
