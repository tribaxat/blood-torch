# Run by verify/vulkan-benchmark.ps1. PyTorch FP32 time of the products of vk_bench_cases in vulkan/main.blood,
# on the GPU PyTorch sees (ROCm, CUDA or Apple's MPS). Every operand is a strided view with the offsets and
# strides of the Vulkan case, so both sides multiply the same layouts. First every product is compared with a
# float64 CPU result under the bound of vk_check_one. Then each is timed as in vk_bench_one: the median of 5 rounds of the
# same number of back-to-back products, by the wall clock from an idle GPU until it is idle again, after 0.5 s of
# discarded rounds. GPU events are not used: with ROCm 10.2 on Windows they gave 0.2 us for products that took
# 15 us by the wall clock.
import platform
import sys
import time

import torch


def case(name, m, n, k, a, b, c, batch=1, alpha=1.0, beta=0.0):
    # a, b and c are (row stride, column stride, batch stride, offset), as in struct VkGemm.
    return dict(name=name, m=m, n=n, k=k, a=a, b=b, c=c, batch=batch, alpha=alpha, beta=beta)


def plain(name, m, n, k):
    return case(name, m, n, k, (k, 1, 0, 0), (n, 1, 0, 0), (n, 1, 0, 0))


def cases():
    out = []
    t = 1024
    for w in (128, 320):
        for i, o in ((w, 3 * w), (w, w), (w, 4 * w), (4 * w, w)):
            out.append(case(f"w{w} forward {i}->{o}", t, o, i, (i, 1, 0, 0), (1, i, 0, 0), (o, 1, 0, 0)))
            out.append(case(f"w{w} input gradient {o}->{i}", t, i, o, (o, 1, 0, 0), (i, 1, 0, 0), (i, 1, 0, 0)))
            out.append(case(f"w{w} weight gradient {i}x{o} accumulate", o, i, t, (1, o, 0, 0), (i, 1, 0, 0), (i, 1, 0, 0), beta=1.0))
        out.append(case(f"w{w} head {w}->257", t, 257, w, (w, 1, 0, 0), (1, w, 0, 0), (257, 1, 0, 0)))
        h, q = w // 32, 3 * w
        out.append(case(f"w{w} scores per head", 128, 128, 32, (q, 1, 32, 0), (1, q, 32, w), (128, 1, 128 * 128, 0), h, 0.1767767))
        out.append(case(f"w{w} probabilities x values", 128, 32, 128, (128, 1, 128 * 128, 0), (q, 1, 32, 2 * w), (w, 1, 32, 0), h))
    out.append(plain("1024x1024x1024", 1024, 1024, 1024))
    out.append(plain("4096x4096x4096", 4096, 4096, 4096))
    return out


def buffer(layout, rows, cols, batch, seed):
    # 24-bit values in [-1, 1), exact in FP32, over the whole span of the view.
    rs, cs, bs, off = layout
    n = off + (batch - 1) * bs + (rows - 1) * rs + (cols - 1) * cs + 1
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 1 << 24, (n,), generator=g) - (1 << 23)).to(torch.float32) / (1 << 23)


def view(flat, layout, rows, cols, batch):
    rs, cs, bs, off = layout
    if batch == 1:
        return flat.as_strided((rows, cols), (rs, cs), off)
    return flat.as_strided((batch, rows, cols), (bs, rs, cs), off)


def operands(p, dev):
    m, n, k, z = p["m"], p["n"], p["k"], p["batch"]
    spans = ((p["a"], m, k, z), (p["b"], k, n, z), (p["c"], m, n, z))
    return [view(buffer(*s, seed).to(dev), *s) for s, seed in zip(spans, (11, 23, 37))]


def product(p, a, b, c):
    # On MPS, PyTorch 2.16.0 writes wrong values when baddbmm_ with beta 0 goes straight into a strided view, so
    # the attention values are computed into a new tensor and copied: the fastest correct way that was found.
    if c.device.type == "mps" and p["batch"] > 1 and p["alpha"] == 1 and p["beta"] == 0 and not c.is_contiguous():
        return c.copy_(torch.bmm(a, b))
    f = c.addmm_ if p["batch"] == 1 else c.baddbmm_
    return f(a, b, beta=p["beta"], alpha=p["alpha"])


def worst(p, a, b, c, got):
    # Largest |gpu - ref| / bound. At most 128 rows of a product, evenly spread, to keep the CPU part short.
    rows = torch.linspace(0, p["m"] - 1, min(p["m"], 128)).round().long()
    a, c, got = (x.index_select(-2, rows).double() for x in (a, c, got))
    b = b.double()
    alpha = torch.tensor(p["alpha"], dtype=torch.float32).double().item()
    old = p["beta"] * c
    want = alpha * (a @ b) + old
    u = 2.0**-24
    gamma = p["k"] * u / (1 - p["k"] * u)
    bound = 2 * gamma * abs(alpha) * (a.abs() @ b.abs()) + 2.0**-23 * (want.abs() + old.abs())
    ratio = ((got - want).abs() / bound).max().item()
    return ratio if ratio == ratio else float("inf")


def gpu_device():
    # The GPU and the call that waits until it is idle.
    if torch.cuda.is_available():
        return torch.device("cuda", 0), torch.cuda.synchronize
    if torch.backends.mps.is_available():
        return torch.device("mps", 0), torch.mps.synchronize
    sys.exit("PyTorch sees no GPU")


def main():
    dev, synchronize = gpu_device()
    torch.set_float32_matmul_precision("highest")
    info = {"python": platform.python_version(), "torch": torch.__version__}
    if dev.type == "mps":
        info |= {
            "device": f"{torch.backends.mps.get_name()} MPS, {torch.backends.mps.get_core_count()} GPU cores",
            "device_memory_bytes": torch.mps.recommended_max_memory(),
        }
    else:
        info |= {
            "hip": torch.version.hip, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0), "device_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "blas_backend": torch.backends.cuda.preferred_blas_library(),
        }
    for key, value in info.items():
        print(f"env,{key},{value}", flush=True)
    ratios = []
    for p in cases():
        host, gpu = operands(p, "cpu"), operands(p, dev)
        product(p, *gpu)
        ratios.append(worst(p, *host, gpu[2].cpu()))
    # The CPU part above shares power and heat with an integrated GPU, so it ends before any timing.
    del host, gpu
    time.sleep(10)
    for p, ratio in zip(cases(), ratios):
        m, n, k, z = p["m"], p["n"], p["k"], p["batch"]
        shape = f"{m}x{n}x{k}x{z}"
        a, b, c = operands(p, dev)
        flops = 2 * m * n * k * z
        reps = max(5, min(2560, 40_000_000_000 // flops))
        times = []
        start = time.perf_counter_ns()
        while len(times) < 5:
            begin = time.perf_counter_ns()
            for _ in range(reps):
                product(p, a, b, c)
            synchronize()
            ns = (time.perf_counter_ns() - begin) / reps
            if begin - start >= 500_000_000:
                print(f"round,{p['name']},{shape},{len(times)},{reps},{ns:.1f}", flush=True)
                times.append(ns)
        ns = sorted(times)[2]
        print(f"torch,{p['name']},{shape},{ns:.1f},{flops / ns:.1f},{ratio:.4f}", flush=True)
    failed = sum(not r <= 1.0 for r in ratios)
    print(f"checked {len(ratios)} products, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
