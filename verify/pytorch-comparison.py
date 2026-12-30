"""Optional PyTorch side of the BloodTorch comparison (docs/pytorch-comparison.md).

Run by verify/pytorch-comparison.ps1, one case per process:
    python -B pytorch-comparison.py <check|time> <fixture dir> <out dir> <case> <1|all> <full|smoke>
    python -B pytorch-comparison.py versions
The cases and the fixtures are those of verify/pytorch-comparison.blood.txt (CPU) and
verify/pytorch-comparison-cuda.blood.txt (cases named cuda_<small|large>_<name>). "check" reads the
files the BloodTorch side wrote to <out dir> and compares them before any timing. "time" checks, then
prints windows. Output lines, one each:
    info,<case>,<name>,<value>
    check,<case>,<what>,<value>,<bound>,<pass|fail>
    unavailable,<case>,<variant>,<reason>
    window,<case>,<variant>,<phase>,<index>,<reps>,<ns>
Python and PyTorch are optional tools: no required check depends on this file. NumPy is not needed.
"""
import math
import os
from pathlib import Path
import re
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_gpu import GPT  # the byte GPT of matched.py: rotary, tied head, LayerNorm, exact GELU

BATCHES = 4
RATE = 0.003
# name -> (layers, width, rows, time, reps), as gcases() in the BloodTorch program.
GPT_CASES = {
    "gpt_l2w64_r16_c32": (2, 64, 16, 32, 10),
    "gpt_l2w64_r16_c128": (2, 64, 16, 128, 3),
    "gpt_l2w64_r4_c512": (2, 64, 4, 512, 2),
    "gpt_l4w128_r8_c128": (4, 128, 8, 128, 2),
}
failed = False


def clean(text):
    """One line without local paths: the reason an environment cannot do something."""
    text = re.sub(r"[A-Za-z]:[\\/][^\s'\"]*", "<path>", " ".join(str(text).split()))
    return text[:300]


def emit(*fields):
    print(",".join(str(f) for f in fields), flush=True)


def load(path, shape):
    t = torch.frombuffer(bytearray(Path(path).read_bytes()), dtype=torch.float32)
    if t.numel() != math.prod(shape):
        raise ValueError(f"{path}: {t.numel()} values, expected {math.prod(shape)}")
    return t.view(shape)


def load_flat(path):
    return torch.frombuffer(bytearray(Path(path).read_bytes()), dtype=torch.float32)


def load_u32(path, n):
    t = torch.frombuffer(bytearray(Path(path).read_bytes()), dtype=torch.int32)
    if t.numel() != n:
        raise ValueError(f"{path}: {t.numel()} values, expected {n}")
    return t.to(torch.int64)


def compare(case, what, ours, theirs, bound, relative):
    """max|a-b| against `bound`, times max|b| when `relative`. A zero bound means bit-equal values."""
    global failed
    ours = ours.detach().cpu().flatten()
    if ours.numel() != theirs.numel():
        emit("check", case, what, "shape", 0, "fail")
        failed = True
        return
    diff = (ours - theirs).abs().max().item() if ours.numel() else 0.0
    scale = theirs.abs().max().item() if relative else 1.0
    ok = bool(diff <= bound * scale) and math.isfinite(diff)
    emit("check", case, what, f"{diff:.9g}", f"{bound * scale:.9g}", "pass" if ok else "fail")
    failed = failed or not ok


# ---------------------------------------------------------------- operators

def op_setup(directory, name):
    kind, variant, g = name.split("_")
    large = g == "l"
    r, c = (4096, 2048) if large else (256, 1024)
    reps = 5 if large else 200
    if kind in ("add", "mul"):
        x = load(f"{directory}/x_{g}.f32", (r, c))
        shapes = {"contiguous": ("y", (r, c)), "row": ("row", (1, c)), "column": ("col", (r, 1))}
        file, shape = shapes[variant]
        y = load(f"{directory}/{file}_{g}.f32", shape)
        return (lambda: x + y) if kind == "add" else (lambda: x * y), reps, 0.0
    if kind == "sum":
        x = load(f"{directory}/x_{g}.f32", (r, c))
        axis = {"axis0": 0, "axis1": 1}[variant]
        return (lambda: x.sum(axis)), reps, 0.0
    if kind == "matmul":
        m, k = (512, 1024) if large else (128, 256)
        n = m
        ta, tb = variant in ("tn", "tt"), variant in ("nt", "tt")
        a = load(f"{directory}/mm_{'at' if ta else 'a'}_{g}.f32", (k, m) if ta else (m, k))
        b = load(f"{directory}/mm_{'bt' if tb else 'b'}_{g}.f32", (n, k) if tb else (k, n))
        # The transposed views are made inside the call, as the BloodTorch side does.
        return (lambda: (a.t() if ta else a) @ (b.t() if tb else b)), (2 if large else 100), 0.0
    raise ValueError(f"unknown case {name}")


def run_op(mode, directory, out, name, threads, smoke):
    fn, reps, _ = op_setup(directory, name)
    raw = load_flat(f"{out}/{name}.result.f32")
    # Every operator case is exact: the fixtures are multiples of 1/4 and no partial sum leaves 2**24 ulps.
    compare(name, "result_vs_bloodtorch", fn(), raw, 0.0, False)
    # Protocol version 2: the BloodTorch parallel (threads "all") and into (not matmul) results are exact too.
    for variant, present in (("parallel", threads == "all"), ("into", not name.startswith("matmul_"))):
        if present:
            compare(name, f"{variant}_result_vs_bloodtorch", fn(), load_flat(f"{out}/{name}.{variant}.result.f32"), 0.0, False)
    if mode == "time" and not failed:
        timed(name, {"library": fn}, reps, smoke, lambda: None)


def timed(case, fns, reps, smoke, sync):
    """Warmup and sample windows of each variant, alternating which variant goes first, as the GPT does."""
    warm, wins = (1, 2) if smoke else (2, 5)
    reps = 1 if smoke else reps
    names = list(fns)
    for i in range(warm + wins):
        for variant in (names if i % 2 == 0 else names[::-1]):
            window(case, variant, "warmup" if i < warm else "sample", i, fns[variant], reps, sync)


def window(case, variant, phase, index, fn, reps, sync):
    sync()
    t0 = time.perf_counter_ns()
    for _ in range(reps):
        fn()
    sync()
    emit("window", case, variant, phase, index, reps, time.perf_counter_ns() - t0)


# ---------------------------------------------------------------- GPT

class Trainer:
    """One AdamW training update of the byte GPT: forward, loss, backward, clipping at 1, AdamW."""

    def __init__(self, shape, flat, compiled):
        layers, width = shape
        self.model = GPT(layers, width)
        self.flat = flat
        self.run = torch.compile(self.model) if compiled else self.model
        self.reset()

    def reset(self):
        offset = 0
        with torch.no_grad():
            for p in self.model.parameters():
                p.copy_(self.flat[offset:offset + p.numel()].view_as(p))
                offset += p.numel()
        if offset != self.flat.numel():
            raise ValueError("weight count mismatch")
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=RATE, betas=(0.9, 0.95), weight_decay=0.05, eps=1e-8)

    def update(self, x, y):
        self.opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.run(x).flatten(0, 1), y.flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        return loss, norm

    def gradients(self, x, y):
        """The loss, the global norm before clipping and each parameter's gradient, before any update."""
        self.opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(self.run(x).flatten(0, 1), y.flatten())
        loss.backward()
        grads = [p.grad.detach().clone() for p in self.model.parameters()]
        self.opt.zero_grad(set_to_none=True)
        return loss.item(), grads


def gradient_max_ratio(grads, flat):
    """Largest error relative to each parameter's own scale, or infinity for invalid data."""
    offset = 0
    worst = 0.0
    for g in grads:
        ref = flat[offset:offset + g.numel()]
        if ref.numel() != g.numel():
            return math.inf
        offset += g.numel()
        diff = (g.flatten() - ref).abs().max().item()
        scale = ref.abs().max().item()
        # max(finite, nan) returns finite. Reject nonfinite operands before aggregating.
        if not math.isfinite(diff) or not math.isfinite(scale):
            return math.inf
        worst = max(worst, diff / max(scale, 1e-30))
    return worst if offset == flat.numel() else math.inf


GPT_TAGS = {"composed": "comp", "specialized": "specialized", "composed_groups": "compgroups"}


def check_gpt(case, variant, tr, out, x, y, threads):
    """Update 0's loss, norm and gradients, then the loss and norm of updates 1 to 3, against every BloodTorch trainer.
    With threads "all" that includes composed_groups (protocol version 4)."""
    global failed
    loss0, grads = tr.gradients(x[0], y[0])
    losses, norms = [], []
    for b in range(BATCHES):
        loss, norm = tr.update(x[b], y[b])
        losses.append(loss.item())
        norms.append(norm.item())
    # A first AdamW step is about sign(g)*rate whatever the clip scale or the betas, so only the later
    # updates show them. Clipping must fire in this trajectory, or the check could not see it.
    clipped = max(norms) > 1.0
    emit("check", case, f"{variant}.clipping_active", f"{max(norms):.9g}", "1", "pass" if clipped else "fail")
    failed = failed or not clipped
    for ours in ("composed", "specialized") + (("composed_groups",) if threads == "all" else ()):
        tag = GPT_TAGS[ours]
        scalars = load(f"{out}/{case}.{tag}.scalars.f32", (2 * BATCHES,))
        flat = load_flat(f"{out}/{case}.{tag}.grad.f32")
        name = f"{variant}_vs_{ours}"
        compare(case, f"{name}.loss0", torch.tensor([loss0]), scalars[0:1], 1e-4, False)
        compare(case, f"{name}.norm", torch.tensor([norms[0]]), scalars[1:2], 1e-4, True)
        for b in range(1, BATCHES):
            compare(case, f"{name}.loss{b}", torch.tensor([losses[b]]), scalars[2 * b:2 * b + 1], 1e-3, False)
            compare(case, f"{name}.norm{b}", torch.tensor([norms[b]]), scalars[2 * b + 1:2 * b + 2], 1e-3, True)
        worst = gradient_max_ratio(grads, flat)
        ok = worst <= 1e-4
        emit("check", case, f"{name}.gradient_per_parameter_max_ratio", f"{worst:.9g}", "0.0001", "pass" if ok else "fail")
        failed = failed or not ok
    tr.reset()


def run_gpt(mode, directory, out, case, threads, smoke):
    layers, width, rows, t, reps = GPT_CASES[case]
    n = rows * t
    g = GPT(layers, width)
    flat = load_flat(f"{directory}/{case}.weights.f32")
    if flat.numel() != sum(p.numel() for p in g.parameters()):
        raise ValueError("weight count mismatch")
    x = load_u32(f"{directory}/{case}.ids.u32", n * BATCHES).view(BATCHES, rows, t)
    y = load_u32(f"{directory}/{case}.targets.u32", n * BATCHES).view(BATCHES, rows, t)
    trainers = {}
    for variant in ("eager", "compiled"):
        try:
            started = time.perf_counter()
            tr = Trainer((layers, width), flat, variant == "compiled")
            check_gpt(case, variant, tr, out, x, y, threads)
            if variant == "compiled":
                emit("info", case, "compile_and_check_seconds", f"{time.perf_counter() - started:.1f}")
            trainers[variant] = tr
        except Exception as error:  # compilation needs a compiler and may be missing here
            if variant == "eager":
                raise
            emit("unavailable", case, variant, f"{type(error).__name__}: {clean(error)}")
    if mode != "time" or failed:
        return
    for tr in trainers.values():
        tr.reset()
    warm, wins = (1, 2) if smoke else (2, 5)
    reps = 1 if smoke else reps
    names = list(trainers)
    for i in range(warm + wins):
        order = names if i % 2 == 0 else names[::-1]
        for variant in order:
            tr = trainers[variant]
            count = [0]

            def step():
                b = (i * reps + count[0]) % BATCHES
                count[0] += 1
                tr.update(x[b], y[b])

            window(case, variant, "warmup" if i < warm else "sample", i, step, reps, lambda: None)


# ---------------------------------------------------------------- CUDA

def run_cuda(mode, directory, out, case, smoke):
    _, geometry, name = case.split("_", 2)
    b_rows, inner, cols = (64, 128, 128) if geometry == "small" else (512, 1024, 512)
    large = geometry == "large"
    xh = load(f"{directory}/cu_x_{geometry}.f32", (b_rows, inner))
    wh = load(f"{directory}/cu_w_{geometry}.f32", (inner, cols))
    bh = load(f"{directory}/cu_b_{geometry}.f32", (cols,))
    dx, dw, db = xh.cuda(), wh.cuda(), bh.cuda()
    dz = dx @ dw + db
    tag = f"{geometry}_{name}"
    sync = torch.cuda.synchronize
    sync()
    if name in ("add_bcast", "mul", "sum_axis0", "matmul"):
        fn = {"add_bcast": lambda: dz + db, "mul": lambda: dz * dz, "sum_axis0": lambda: dz.sum(0), "matmul": lambda: dx @ dw}[name]
        reps = (10 if large else 200)
        raw = load_flat(f"{out}/{tag}.result.f32")
        # Add, multiply and the product are one correctly rounded operation per element or an exact
        # integer sum, so they are bit-equal. A column sum of the large model may leave the exact
        # range of FP32, so it gets a bound of 1e-6 of the largest value.
        bound = 1e-6 if name == "sum_axis0" else 0.0
        compare(case, "result_vs_bloodtorch", fn(), raw, bound, name == "sum_axis0")
        fns = {"library": fn}
        if name == "matmul":
            # The lattice makes any matmul exact, so it cannot show TF32. Full-mantissa operands can:
            # both sides must be within 1e-5 of the largest value of a float64 product of the same files.
            rx = load(f"{directory}/cu_rx_{geometry}.f32", (b_rows, inner))
            rw = load(f"{directory}/cu_rw_{geometry}.f32", (inner, cols))
            exact = (rx.double() @ rw.double()).flatten()
            compare(case, "random_pytorch_vs_float64", (rx.cuda() @ rw.cuda()), exact, 1e-5, True)
            compare(case, "random_bloodtorch_vs_float64", load_flat(f"{out}/{tag}.random.f32").double(), exact, 1e-5, True)
    else:
        # One function for both variants: "library" runs it eagerly, "compiled" through torch.compile
        # (Inductor with Triton kernels on CUDA). Both are checked against BloodTorch before any timing.
        def model(x, w, b):
            z = x @ w + b
            return (z * z).sum()  # the same graph as the BloodTorch side: Mul(z, z)

        ref = load(f"{out}/{tag}.loss.f32", (1,))
        grads = {label: load_flat(f"{out}/{tag}.{label}.f32") for label in ("grad_w", "grad_b")} if name == "backward" else {}
        fns = {}
        for variant in ("library", "compiled"):
            try:
                started = time.perf_counter()
                run = torch.compile(model) if variant == "compiled" else model
                prefix = "" if variant == "library" else "compiled."
                w = wh.cuda().requires_grad_()
                b = bh.cuda().requires_grad_()
                loss = run(dx, w, b)
                compare(case, f"{prefix}loss_vs_bloodtorch", loss.detach().reshape(1), ref, 1e-5, True)
                if name == "backward":
                    loss.backward(retain_graph=True)
                    for label, grad in (("grad_w", w.grad), ("grad_b", b.grad)):
                        compare(case, f"{prefix}{label}_vs_bloodtorch", grad, grads[label], 1e-4, True)
                    w.grad = None
                    b.grad = None

                    def fn(loss=loss, w=w, b=b):
                        loss.backward(retain_graph=True)
                        w.grad.cpu(), b.grad.cpu()
                        w.grad = None
                        b.grad = None
                else:
                    def fn(run=run):
                        run(xh.cuda(), wh.cuda().requires_grad_(), bh.cuda().requires_grad_())
                fn()  # a second call, so a recompile or a refused replay shows here and not in a window
                sync()
                if variant == "compiled":
                    emit("info", case, "compile_and_check_seconds", f"{time.perf_counter() - started:.1f}")
                fns[variant] = fn
            except Exception as error:  # compiling on CUDA needs Triton and a C++ compiler
                if variant == "library":
                    raise
                emit("unavailable", case, variant, f"{type(error).__name__}: {clean(error)}")
        reps = (3 if large else 50) if name == "backward" else (3 if large else 100)
    emit("info", case, "device", torch.cuda.get_device_name(0))
    if mode == "time" and not failed:
        timed(case, fns, reps, smoke, sync)


def versions():
    emit("info", "env", "python", sys.version.split()[0])
    emit("info", "env", "torch", torch.__version__)
    emit("info", "env", "torch_cuda", torch.version.cuda)
    emit("info", "env", "cuda_available", torch.cuda.is_available())
    if torch.cuda.is_available():
        emit("info", "env", "cudnn", torch.backends.cudnn.version())
        emit("info", "env", "device", torch.cuda.get_device_name(0))
        try:  # the cuBLAS that runs the CUDA products, asked through the handle PyTorch itself uses
            import ctypes
            handle = ctypes.c_void_p(torch.cuda.current_blas_handle())
            value = ctypes.c_int()
            status = ctypes.WinDLL("cublas64_13.dll").cublasGetVersion_v2(handle, ctypes.byref(value))
            emit("info", "env", "cublas_version", value.value if status == 0 else f"unavailable: status {status}")
        except Exception as error:
            emit("info", "env", "cublas_version", "unavailable: " + clean(error))
    emit("info", "env", "default_threads", torch.get_num_threads())
    emit("info", "env", "mkl", torch.backends.mkl.is_available())
    emit("info", "env", "openmp", torch.backends.openmp.is_available())
    mkl = [l.strip(" -") for l in torch.__config__.show().splitlines() if "Math Kernel Library" in l]
    emit("info", "env", "mkl_library", clean(mkl[0]) if mkl else "unavailable")
    emit("info", "env", "matmul_precision", torch.get_float32_matmul_precision())
    emit("info", "env", "tf32_matmul", torch.backends.cuda.matmul.allow_tf32)
    try:
        import triton
        emit("info", "env", "triton", triton.__version__)
    except Exception as error:
        emit("info", "env", "triton", "unavailable: " + clean(error))


def main():
    if sys.argv[1:] == ["versions"]:
        versions()
        return 0
    if len(sys.argv) != 7 or sys.argv[1] not in ("check", "time") or sys.argv[5] not in ("1", "all") or sys.argv[6] not in ("full", "smoke"):
        print(__doc__, file=sys.stderr)
        return 2
    mode, directory, out, case, threads, scale = sys.argv[1:]
    smoke = scale == "smoke"
    torch.set_float32_matmul_precision("highest")
    if threads == "1" and not case.startswith("cuda_"):
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    emit("info", case, "threads", torch.get_num_threads())
    if case.startswith("cuda_"):
        run_cuda(mode, directory, out, case, smoke)
    elif case in GPT_CASES:
        run_gpt(mode, directory, out, case, threads, smoke)
    else:
        run_op(mode, directory, out, case, threads, smoke)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
