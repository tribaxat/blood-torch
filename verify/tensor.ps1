#Requires -Version 7.4
# Build the tensor example in a fresh workspace and require the compiler to
# reject unsafe aliasing with the expected diagnostic.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. "$root/scripts/windows.ps1"
$old = $env:Path,$env:BLOOD_CC,$env:LIB
$dir = New-Item -ItemType Directory -Path "$root/runs/tensor-$([guid]::NewGuid().ToString('n'))"
New-Item -ItemType Directory -Path "$dir/lib","$dir/app" | Out-Null
Get-ChildItem "$root/*.blood" -File | Where-Object { $_.Name -ne 'workspace.blood' -and $_.Name -notmatch '^checks|_tests' } | Copy-Item -Destination "$dir/lib"
'Workspace { members: ["lib","app"] }' | Set-Content "$dir/workspace.blood" -Encoding ascii
'Package { name: "tensor_demo", entry: "tensor_demo.main", deps: [Dep { name: "bloodtorch", source: .Path { path: "../lib" }, caps: [.Scheduler] }] }' | Set-Content "$dir/app/package.blood" -Encoding ascii
$cases = [ordered]@{
    'add_into reads its output directly' = 'call_aliases', 'let b = bloodtorch.Tensor.zeros([4])?
        t.add_into(t.view(),b.view())?'
    'add_into reads a named output view' = 'call_aliases', 'let b = bloodtorch.Tensor.zeros([4])?
        let v = t.view()
        t.add_into(v,b.view())?'
    'add_into reads a cloned output view' = 'call_aliases', 'let b = bloodtorch.Tensor.zeros([4])?
        let v = t.view().clone()
        t.add_into(v,b.view())?'
    'write under a live view' = 'live_view', 'let v = t.view()
        t.set([0],1.0)
        assert v.at([0]) == 0.0'
    'release under a live view' = 'live_view', 'let v = t.view()
        bloodtorch.Tensor.release(move t)
        assert v.at([0]) == 0.0'
    'use after release' = 'use_after_move', 'bloodtorch.Tensor.release(move t)
        assert t.at([0]) == 0.0'
    'use tape after release' = 'use_after_move', 'let g = bloodtorch.GradTape.new(true)
        bloodtorch.GradTape.release(move g)
        assert g.len() == 0'
    'replace private storage' = 'sealed_field_write', 't.data = Vec.new<f32>()'
    'construct from raw fields' = 'privacy_violation', 'let u = bloodtorch.Tensor { data: Vec.new<f32>(), layout: t.layout() }
        assert u.at([0]) == 0.0'
    'write under a live derived view' = 'live_view', 'let v = t.view().slice(0,1,3)?.permute([0])?
        t.set([0],1.0)
        assert v.at([0]) == 0.0'
    'write under a live writable view' = 'live_view', 'let w = t.view_mut().slice(0,0,2)?
        t.set([0],1.0)
        w.set([0],2.0)'
    'read under a live writable view' = 'live_view', 'let w = t.view_mut()
        let x = t.at([0])
        w.set([0],x)'
    'release under a live writable view' = 'live_view', 'let w = t.view_mut().reshape([2,2])?
        bloodtorch.Tensor.release(move t)
        assert w.at([0,0]) == 0.0'
    'write through a read-only view' = 'dot_call', 'let v = t.view().broadcast([2,4])?
        v.set([0,0],1.0)'
    'construct a view from raw fields' = 'privacy_violation', 'let w = bloodtorch.TensorViewMut { data: t.values_mut(), layout: t.layout() }
        assert w.at([0]) == 0.0'
    'construct a layout from raw fields' = 'privacy_violation', 'let l = bloodtorch.Layout { rank: 1, dims: [4,1,1,1,1,1,1,1], steps: [0,1,1,1,1,1,1,1], offset: 0, count: 4 }
        assert l.len() == 4'
}
Push-Location $dir
try {
    # The Python launcher is installed in WINDIR itself, so leave that out.
    $env:Path = "$root/.tools/bin;$root/.tools/llvm/bin;$env:WINDIR/System32"
    $env:BLOOD_CC = "$root/.tools/llvm/bin/clang-23.exe"
    $env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
    if (Get-Command python,python3,py -ErrorAction SilentlyContinue) { throw 'Python is on the restricted path' }
    Copy-Item "$root/examples/tensor/main.blood" app/main.blood
    blood check
    if ($LASTEXITCODE) { throw 'Fresh check failed' }
    blood build tensor_demo.main --release -o tensor.exe
    if ($LASTEXITCODE) { throw 'Fresh build failed' }
    ./tensor.exe
    if ($LASTEXITCODE) { throw 'Fresh example failed' }
    # Cloning the owner gives independent storage. Cloning only its view still aliases it.
    @'
namespace tensor_demo
pub fn main() fails { bloodtorch.TensorError } {
    let t = bloodtorch.Tensor.zeros([4])?
    let b = bloodtorch.Tensor.zeros([4])?
    let copy = t.clone()
    let v = copy.view()
    t.add_into(v,b.view())?
}
'@ | Set-Content app/main.blood -Encoding ascii
    blood check
    if ($LASTEXITCODE) { throw 'An independent tensor must be a valid add_into input' }
    foreach ($name in $cases.Keys) {
        $code,$body = $cases[$name]
        @"
namespace tensor_demo
pub fn main() fails { bloodtorch.TensorError } {
    let t = bloodtorch.Tensor.zeros([4])?
        $body
}
"@ | Set-Content app/main.blood -Encoding ascii
        $out = (blood check 2>&1 | Out-String)
        if ($LASTEXITCODE -eq 0) { throw "Compiler accepted: $name" }
        if ($out -notmatch "rejected $code\b") { throw "Wrong diagnostic for ${name}: $out" }
        Write-Output "rejected as expected: $name ($([regex]::Match($out,'rejected (\w+)').Groups[1].Value))"
    }
    foreach ($index in '[4]','[0,0]','[]') {
        @"
namespace tensor_demo
pub fn main() fails { bloodtorch.TensorError } {
    let t = bloodtorch.Tensor.zeros([4])?
    t.set($index,1.0)
}
"@ | Set-Content app/main.blood -Encoding ascii
        blood build tensor_demo.main --release -o trap.exe | Out-Null
        if ($LASTEXITCODE) { throw "Trap fixture did not build for $index" }
        $out = (./trap.exe 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -ne 101) { throw "Index $index exited with ${LASTEXITCODE}: $out" }
        Write-Output "trapped as expected: index $index"
    }
} finally {
    Pop-Location
    $env:Path,$env:BLOOD_CC,$env:LIB = $old
}
# The last trap leaves exit code 101, which the CI shell would report.
exit 0
