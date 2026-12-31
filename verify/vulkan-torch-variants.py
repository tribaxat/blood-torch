# Two other ways to run the PyTorch side of verify/vulkan-torch.py, timed with the same rounds and warm-up:
#   contiguous   torch.matmul of plain row-major operands into a plain result, without alpha or accumulation
#   hipblaslt    the layouts of the comparison, with PyTorch's other BLAS library requested. PyTorch may refuse and
#                keep its default: the first line of the output names the library it used. Not on Apple's MPS.
# Usage from the repository root: python verify/vulkan-torch-variants.py contiguous|hipblaslt
import importlib.util
import sys
import time

import torch

spec = importlib.util.spec_from_file_location("vulkan_torch", "verify/vulkan-torch.py")
vt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vt)
variant = sys.argv[1]
if variant not in ("contiguous", "hipblaslt"):
    sys.exit("contiguous or hipblaslt")
dev, synchronize = vt.gpu_device()
if dev.type == "cuda":
    if variant == "hipblaslt":
        torch.backends.cuda.preferred_blas_library("hipblaslt")
    print(f"env,blas_backend,{torch.backends.cuda.preferred_blas_library()}", flush=True)
elif variant == "hipblaslt":
    sys.exit("hipblaslt needs ROCm")
for p in vt.cases():
    m, n, k, z = p["m"], p["n"], p["k"], p["batch"]
    if variant == "contiguous":
        head = () if z == 1 else (z,)
        a, b = (torch.rand(head + s, device=dev) * 2 - 1 for s in ((m, k), (k, n)))
        out = torch.empty(head + (m, n), device=dev)
        run = lambda: torch.matmul(a, b, out=out)
    else:
        a, b, c = vt.operands(p, dev)
        run = lambda: vt.product(p, a, b, c)
    flops = 2 * m * n * k * z
    reps = max(5, min(2560, 40_000_000_000 // flops))
    times = []
    start = time.perf_counter_ns()
    while len(times) < 5:
        begin = time.perf_counter_ns()
        for _ in range(reps):
            run()
        synchronize()
        ns = (time.perf_counter_ns() - begin) / reps
        if begin - start >= 500_000_000:
            times.append(ns)
    ns = sorted(times)[2]
    print(f"{variant},{p['name']},{m}x{n}x{k}x{z},{ns:.1f},{flops / ns:.1f}", flush=True)
