import sys, time, warnings, importlib
warnings.filterwarnings("ignore")
sys.path.insert(0, "verify")
import torch
vt = importlib.import_module("vulkan-torch"); dev = torch.device("mps")
inplace = lambda p,a,b,c: c.baddbmm_(a,b,beta=p["beta"],alpha=p["alpha"])
ways = {"baddbmm + copy": lambda p,a,b,c: c.copy_(torch.baddbmm(c,a,b,beta=p["beta"],alpha=p["alpha"])), "bmm + copy": lambda p,a,b,c: c.copy_(torch.bmm(a,b))}
for p in vt.cases():
    if "probabilities" not in p["name"]: continue
    for beta in (0.0, 0.5, 1.0):
        q = dict(p, beta=beta); h, g = vt.operands(q,"cpu"), vt.operands(q,dev); inplace(q,*g)
        print(f"{p['name']} in-place strided beta {beta}: error/bound {vt.worst(q,*h,g[2].cpu()):.4g}")
    h = vt.operands(p,"cpu")
    for rep in range(2):
        for name,f in ways.items():
            g = vt.operands(p,dev); f(p,*g); ratio = vt.worst(p,*h,g[2].cpu()); ts=[]; start=time.perf_counter_ns()
            while len(ts)<5:
                t=time.perf_counter_ns()
                for _ in range(2560): f(p,*g)
                torch.mps.synchronize(); e=time.perf_counter_ns()
                if t-start>=5e8: ts.append((e-t)/2560e3)
            print(f"{p['name']} {name}: {sorted(ts)[2]:.1f} us error/bound {ratio:.4g}")
