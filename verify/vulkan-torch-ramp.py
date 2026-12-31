# How long the GPU needs to reach full speed: PyTorch's wall time per product in rounds of 20, after the GPU was
# idle for 5 s. Prints the round's start in ms after the first round and the time per product in us.
# Usage from the repository root: python verify/vulkan-torch-ramp.py
import importlib.util
import time

import torch

spec = importlib.util.spec_from_file_location("vulkan_torch", "verify/vulkan-torch.py")
vt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vt)
dev = torch.device("cuda", 0)
for name in ("w128 forward 128->384", "w320 forward 320->1280"):
    p = next(q for q in vt.cases() if q["name"] == name)
    ops = vt.operands(p, dev)
    for _ in range(20):
        vt.product(p, *ops)
    torch.cuda.synchronize()
    for attempt in range(3):
        time.sleep(5)
        start = time.perf_counter_ns()
        rows = []
        while time.perf_counter_ns() - start < 1_000_000_000:
            begin = time.perf_counter_ns()
            for _ in range(20):
                vt.product(p, *ops)
            torch.cuda.synchronize()
            rows.append((begin - start, time.perf_counter_ns() - begin))
        for at, ns in rows:
            print(f"ramp,{name},{attempt},{at / 1e6:.1f},{ns / 20e3:.1f}", flush=True)
