#Requires -Version 7.4
# Prove that optimizer and schedule state survives a new process. Process one
# trains three AdamW updates, saves the state, then runs a fourth update.
# Process two starts from the saved bytes and the printed values and runs the
# same fourth update. The values must agree in every bit. Then a state file
# with a wrong name and a state file with a flipped byte must be refused with
# no change.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = New-Item -ItemType Directory -Path "$root/runs/optimizers-$([guid]::NewGuid().ToString('n'))"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
'Package { name: "optim_demo", entry: "optim_demo.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [.Scheduler] }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
@'
namespace optim_demo

fn tensor(x: f32) -> bloodtorch.Tensor fails { bloodtorch.TensorError } {
    bloodtorch.Tensor.from_vec(Vec.filled<f32>(1,x),[])?
}

// loss = a*x + b*b + a*b. The gradient depends on both parameters, so a wrong
// restored value or moment changes the next update.
fn grads(mut ps: bloodtorch.ParamSet, a: bloodtorch.ParamId, b: bloodtorch.ParamId, x: f32) fails { bloodtorch.TensorError, bloodtorch.TapeError } {
    let t = bloodtorch.GradTape.new(true)
    let av = t.param(ps,a)?
    let bv = t.param(ps,b)?
    let k = t.input(tensor(x)?)
    let loss = t.add(ps,t.add(ps,t.mul(ps,av,k)?,t.mul(ps,bv,bv)?)?,t.mul(ps,av,bv)?)?
    ps.zero_grad()
    t.backward(mut ps,loss)?
}

fn show(ps: bloodtorch.ParamSet, a: bloodtorch.ParamId, b: bloodtorch.ParamId) -> str {
    "${ps.value(a).at([]).to_bits()} ${ps.value(b).at([]).to_bits()}"
}

pub fn main() fails { bloodtorch.TensorError, bloodtorch.TapeError, bloodtorch.ParamError, bloodtorch.OptimError, std.sys.IoError, std.Malformed } {
    provide { std.sys.Host } {
        let args = std.os.args()
        let ps = bloodtorch.ParamSet.new()
        let a = ps.register(if args[0] == "wrong" { "other" } else { "a" },tensor(1.0)?)?
        let b = ps.register("b",tensor(-2.0)?)?
        let schedule = bloodtorch.Schedule.Linear { peak: 0.1, warmup: 2, total: 8, floor: 0.01 }
        let opt = bloodtorch.Optimizer.new(ps,.Adamw,schedule,0.05,.Some(1.0),0.95)?
        if args[0] == "save" {
            for k in 0..3 { grads(mut ps,a,b,1.0+k.to_f32())?; let _ = opt.step(mut ps)? }
            let fd = std.sys.Fs.open(args[1],.CreateNew)?
            {
                defer std.sys.Fs.close(move fd)?
                std.sys.Fs.write_all(fd,opt.save(ps)?)?
            }
            std.sys.Stdio.write_out("after3 ${show(ps,a,b)}\n")?
            grads(mut ps,a,b,4.0)?
            let _ = opt.step(mut ps)?
            std.sys.Stdio.write_out("after4 ${show(ps,a,b)} steps ${opt.steps}\n")?
        } else {
            // Rebuild the values from their bit patterns, load, and run the fourth update.
            ps.set(a,[],std.f32.from_bits((std.num.parse_u64(args[2]) ?? 0).to_u32()))
            ps.set(b,[],std.f32.from_bits((std.num.parse_u64(args[3]) ?? 0).to_u32()))
            let bytes = std.sys.Fs.read_regular_bounded_nofollow(args[1],1048576)?
            let before = "${show(ps,a,b)}"
            let flipped = Vec.new<u8>()
            for x in bytes.view_of() { flipped.push(x) }
            if args[0] == "flip" { flipped[0] = flipped[0] ^ 1 }
            opt.load(ps,flipped)?
            grads(mut ps,a,b,4.0)?
            let _ = opt.step(mut ps)?
            std.sys.Stdio.write_out("after4 ${show(ps,a,b)} steps ${opt.steps} before ${before}\n")?
        }
    }
}
'@ | Set-Content "$dir/app/main.blood" -Encoding ascii
Push-Location $dir
try {
    # The Python launcher is installed in WINDIR itself, so leave that out.
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    if (Get-Command python,python3,py -ErrorAction SilentlyContinue) { throw 'Python is on the restricted path' }
    blood build optim_demo.main --release -o optim.exe
    if ($LASTEXITCODE) { throw 'Build failed' }
    $one = (./optim.exe save state.bin | Out-String).Trim()
    if ($LASTEXITCODE) { throw "Process one failed: $one" }
    $lines = $one -split "`r?`n"
    $m3 = [regex]::Match($lines[0],'^after3 (\d+) (\d+)$')
    $m4 = [regex]::Match($lines[1],'^after4 (\d+) (\d+) steps 4$')
    if (!$m3.Success -or !$m4.Success) { throw "Unexpected output from process one: $one" }
    $two = (./optim.exe load state.bin $m3.Groups[1].Value $m3.Groups[2].Value | Out-String).Trim()
    if ($LASTEXITCODE) { throw "Process two failed: $two" }
    $got = [regex]::Match($two,'^after4 (\d+) (\d+) steps 4 ')
    if (!$got.Success -or $got.Groups[1].Value -ne $m4.Groups[1].Value -or $got.Groups[2].Value -ne $m4.Groups[2].Value) {
        throw "Restored update differs: $($lines[1]) versus $two"
    }
    Write-Output "restored update matches bit for bit: $($lines[1])"
    foreach ($mode in 'wrong','flip') {
        $out = (./optim.exe $mode state.bin $m3.Groups[1].Value $m3.Groups[2].Value 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -eq 0) { throw "Process accepted a $mode state: $out" }
        if ($out -match 'after4') { throw "Process updated after refusing a $mode state: $out" }
        Write-Output "refused as expected: $mode state (exit $LASTEXITCODE)"
    }
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
}
# A refused state exits nonzero, which the CI shell would report.
exit 0
