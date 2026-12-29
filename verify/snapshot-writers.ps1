#Requires -Version 7.4
# Encode the same live state with the worker's bounded writer and the library.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
. "$PSScriptRoot/worker-fixture.ps1"
. "$root/scripts/windows.ps1"
$dir = (New-Item -ItemType Directory "$root/runs/writers-$([guid]::NewGuid())").FullName
'Package { name: "bloodtorch", entry: "bloodtorch.main" }' | Set-Content "$dir/package.blood" -Encoding ascii
Get-ChildItem "$root/*.blood" -File | Where-Object {
    $_.Name -notin 'package.blood','workspace.blood','checks.blood' -and $_.Name -notlike '*_tests.blood'
} | Copy-Item -Destination $dir
@'
namespace bloodtorch

pub fn main() fails { std.sys.IoError, std.Malformed } {
    provide { std.sys.Host } {
        let args = std.os.args()
        let full = std.sys.Fs.read_regular_bounded_nofollow(args[0],8388608)?
        let s = restore_training(full.view_of(),42,true)?
        assert s.opt.step == 2
        let model = std.sys.Fs.read_regular_bounded_nofollow(args[1],8388608)?
        for resume in [true,false] {
            let streamed = if resume { full.view_of() } else { model.view_of() }
            let encoded = checkpoint(s,resume)
            assert encoded.len() == streamed.len()
            for i in 0..encoded.len() { assert encoded[i] == streamed[i] }
        }
    }
}
'@ | Set-Content "$dir/main.blood" -Encoding ascii
$old = $env:Path,$env:BLOOD_CC,$env:LIB
Push-Location $dir
try {
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:Path"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc/lib/x64;$sdk/ucrt/x64;$sdk/um/x64;$env:LIB"
    blood build bloodtorch.main --release -o compare.exe
    foreach ($version in 1,2,3) {
        # checkpoint() records the default context, row count and worker count.
        $open = @{docs=@('A little tree. '*64);size='small';seed=42;workers=8}
        $step = @{op='step';rate=0.002}
        if ($version -gt 1) { $open.memory=$true; $open.merges=8; $step.ema=0.25 }
        if ($version -eq 3) { $open.size='1x32' }
        $full = @{op='save';resume=$true;versioned=($version -eq 3);path="$dir/BTR$version.btr"}
        $model = @{op='save';versioned=($version -eq 3);path="$dir/BT0$version.bt"}
        $replies = Invoke-WorkerFixture @($open,$step,$step,$full,$model)
        if ($replies[3].step -ne 2 -or $replies[4].step -ne 2) { throw 'Missing second update' }
        foreach ($file in $full.path,$model.path) {
            $magic = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($file),0,4)
            if ($magic -cne [IO.Path]::GetFileNameWithoutExtension($file)) { throw "Unexpected format $magic" }
        }
        ./compare.exe $full.path $model.path
        Write-Output "BT0$version and BTR$version match the library byte for byte"
    }
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
}
