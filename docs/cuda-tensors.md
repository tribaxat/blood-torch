# CUDA tensors

This API is new in 0.5.0. It lives in [gpu/tensor_cuda.blood](../gpu/tensor_cuda.blood) (tensors and operators) and [gpu/tensor_cuda_tape.blood](../gpu/tensor_cuda_tape.blood) (the tape) and is part of the CUDA build only. The root package, the CPU worker and `Tensor.to(.Cuda { .. })` are unchanged: the root still answers `UnavailableDevice`, because it links no accelerator. The CPU tape still records CPU tensors only. Device code never falls back to the CPU. The tape and the gradients are described under [Gradients](#gradients).

```blood
provide { bloodtorch.Cuda } {
    let c = bloodtorch.CudaContext.open(0)?
    let a = bloodtorch.Tensor.zeros([2,3])?
    let da = bloodtorch.CudaTensor.upload(mut c,a.view().transpose(0,1)?)?
    let sum = bloodtorch.CudaTensor.reduce(mut c,da,[0],false,.Sum)?
    let host = bloodtorch.CudaTensor.download(c,sum)?
    bloodtorch.CudaTensor.release(mut c,move sum)?
    bloodtorch.CudaTensor.release(mut c,move da)?
    bloodtorch.CudaContext.close(move c)?
}
```

The [backend contract](backend.md) wraps this API as `CudaBackend`, with an explicit device request, a dispatch diagnostic and typed refusals that leave the counters unchanged. This page stays the reference for the tensors themselves.

## Ownership and transfer

- `CudaContext` owns the primary context of one device, a cuBLAS handle and the kernel module. It counts the device bytes it allocated (`live()`). Close it after releasing every tensor. `launched(op)` counts its successful launches of the Add, Mul and Sum kernels and of cuBLAS (Matmul). A tensor belongs to the context that made it: any call that gets another context's tensor is `CudaError.ForeignTensor` and changes nothing. A tensor of a closed context is not detected once a new context reuses its identity.
- `CudaTensor` is the sole owner of one device allocation. It has no destructor: call `CudaTensor.release(mut c, move t)`. Forgetting leaves `live()` above zero. A mistaken release through another
  context consumes the handle and reports `ForeignTensor`. The original
  context still counts that allocation until `close` releases it. Always
  release through the owner and discard every handle before closing.
- `upload(mut c, view)` copies the whole storage behind a `TensorView` and keeps its layout, so a transposed, sliced or broadcast view stays one on the device. A slice therefore uploads its parent's storage. The device copy is a snapshot: later host writes are not visible.
- `download(c, t)` returns new contiguous host storage in row-major order. A tensor that already is row-major from offset 0 (every operator result) is adopted without a second copy. Other layouts are gathered like `to_tensor`.
- `zeros(mut c, shape, dtype)` allocates and clears. Results of operators are new contiguous tensors at offset 0.
- Every transfer and operator waits for the device, so a failure belongs to the call that caused it.
- A released block is not always returned to the driver. The context keeps up to 64 freed blocks and 32 MiB, reuses one for the next request of exactly its size, and frees them all in `close`. The driver sees fewer allocations, which cost far more than a launch at the sizes of a layer. Cached bytes are not in `live()`, `limit` counts `live()` only, and a driver allocation refusal with a nonempty cache triggers a flush and one retry. With an empty cache the refusal returns `OutOfMemory` immediately. A reused block is not cleared: every operator writes its whole result, and `zeros` clears its own. A free that the driver refuses while a block is evicted is reported as `CudaError.Driver` with `CudaCall.Free` by the call that caused it. The driver's free memory can read up to 32 MiB lower than `live()` explains until `close`.

## Supported subset

| Operation | Call | Rules |
| --- | --- | --- |
| Add, multiply | `binary(mut c, a, b, .Add \| .Mul)` | NumPy broadcasting, any rank up to 8, any strides and offset. One thread per result element. Bit-identical to the CPU. |
| Sum | `reduce(mut c, a, axes, keep, .Sum)` | Any axes and layout. The [large scalar path](#scalar-sums) uses 16 blocks. Other nonempty reductions use one block per output. Both accumulate in FP64 and round once to FP32 within the [sum tolerance](#tolerances). An empty group gives +0.0. |
| Matrix product | `matmul(mut c, a, b)` | Rank 2, FP32, cuBLAS `Sgemm`. Each operand must be a plain or a transposed matrix, which includes slices of a larger matrix. |

Only FP32 exists. `zeros` with another dtype is `TensorError.UnsupportedDType`.

## Scalar sums

A contiguous group of at least 65,536 elements reduced to one output uses
`loss_f32`, including a slice with an offset and a result with kept axes.
Each of 16 blocks uses 64 threads. Each of the 1,024 lanes starts at
−0.0, reads every 1,024th input and publishes an FP64 partial to an
[8 KiB module buffer](memory.md#cuda-tensor-cache). After a block barrier,
the leader increments a device-wide counter with acquire/release ordering.
The last block finishes the original tree at offsets 512, 256, 128 and 64
in registers and offsets 32 down to 1 in shared memory. It rounds once to
FP32. Scheduling cannot change that order. The parameter upload
clears the counter before each launch. One `Sum` launch is counted and
the call still waits for its kernel. Concurrent use of a context remains
unsupported.

## Gradients

The first leaf fixes the context for the graph. An input or parameter
from another context returns `CudaError.ForeignTensor` before upload.
After `clear` a tape can start over. Backward drops singleton broadcast
axes from each contribution before adding it to a matrix gradient. This
preserves the rank of a shared matrix product for either operand order.

`CudaTape` records a graph of device tensors and runs backward on the device. It follows [GradTape](autograd.md) for the subset above: add and multiply with broadcasting, sum over any axes, and rank 2 matrix products. Values and gradients stay on the device. Only the gradient of each parameter is read back, once, at the end of `backward`, and added into the host `ParamSet`. The CPU package does not know the tape: it is in the CUDA build only.

```blood
provide { bloodtorch.Cuda } {
    let c = bloodtorch.CudaContext.open(0)?
    let ps = bloodtorch.ParamSet.new()      // parameters live on the host, as for the CPU tape
    let w = ps.add(w0)?
    let b = ps.add(b0)?
    for step in 0..steps {
        let t = bloodtorch.CudaTape.new()
        let vw = bloodtorch.CudaTape.param(mut c,mut t,ps,w)?    // copies the current value to the device
        let vb = bloodtorch.CudaTape.param(mut c,mut t,ps,b)?
        let vx = bloodtorch.CudaTape.input(mut c,mut t,batch.view())?   // a constant, any layout
        let y = bloodtorch.CudaTape.matmul(mut c,mut t,vx,vw)?
        let z = bloodtorch.CudaTape.binary(mut c,mut t,y,vb,.Add)?
        let q = bloodtorch.CudaTape.binary(mut c,mut t,z,z,.Mul)?
        let loss = bloodtorch.CudaTape.reduce(mut c,mut t,q,[0,1],false,.Sum)?
        bloodtorch.CudaTape.backward(mut c,t,mut ps,loss)?    // adds into ps.grad(w) and ps.grad(b)
        bloodtorch.CudaTape.clear(mut c,mut t)?               // frees every device value
        ps.step_sgd(0.01)                                     // the update runs on the host
        ps.zero_grad()
    }
    bloodtorch.CudaContext.close(move c)?
}
```

| Call | Role |
| --- | --- |
| `CudaTape.new()` | An empty tape. It always records. There is no inference mode: use the tensors directly. |
| `param(mut c, mut t, ps, id)` | A trainable leaf. Copies the current value of the parameter to the device and records its slot, edit count and digest. Calling it twice makes two leaves, and their gradients add. |
| `input(mut c, mut t, view)` | A constant. Uploads the whole storage behind the view and keeps its layout, so a transposed, sliced or broadcast view stays one. It gets no gradient. |
| `binary`, `reduce`, `matmul` | As the `CudaTensor` calls of the same name, on `Var`s. An op outside the subset is refused and pushes nothing. |
| `download(c, t, v)` | The value of a node as host storage. |
| `backward(mut c, t, mut ps, root)`, `backward_with(.., seed)` | Seeds a root of one element with 1, or a root of any shape with a seed of that shape (a host `Tensor`). |
| `clear(mut c, mut t)` | Frees every device value of the tape and keeps the tape for reuse. A tape has no destructor: clear it before `close`. |

It keeps these guarantees of the CPU tape, and the check exercises each:

- **Refusals come before any work.** The order is `UnknownVar` (a `Var` out of range, which a `Var` of a longer tape also is), then `NonScalarRoot` for `backward` (it reads the length of the root first), then `CudaError.ForeignTensor` (a tape that holds a tensor of another context), `SeedShape`, `UnknownParam` and `Stale`. Only parameters that feed the root are checked for staleness. None allocates, launches or writes a gradient. A parameter is stale when its shape, its edit count or the digest of its values differs from the leaf. Writing back the same value is stale too.
- **A refused operation leaves nothing behind.** A shape error, an unsupported op or an allocation that fails pushes no node and frees what it made.
- **Failures leave the gradients as they were.** Backward reads gradients into host buffers, releases its scratch pool, then adds the gradients to the set. A failed final eviction reports `CudaError.Driver` with `CudaCall.Free` before the first write. The final pool sweep preserves any earlier backward error. Within an operator, a failed discard can take precedence over a launch or copy error.
- **Constants get no gradient.** A node that no parameter feeds has no buffer and no rule, so backward launches nothing for it.
- **A value used twice accumulates.** Each use adds into the gradient of the value, and so does a second `backward`. `backward` never clears: `ps.zero_grad()` does, on the host.
- **Memory returns.** `backward` frees all it allocated and `clear` frees the tape, so `live()` is back at its start.

Both tapes use the same two-lane [host digest](autograd.md#holes-and-how-they-are-closed).
Sharing it keeps the staleness rule consistent and exercises it in CPU CI.
It includes the sign of zero. A replacement with different values can
still pass if its shape and edit count match and the non-cryptographic
64-bit digest collides. Record a new tape after replacing a set.

Differences from the CPU tape

- The first contribution to a gradient becomes the gradient. Later ones are add kernels, as the CPU adds into zeros. That differs from adding into zeros only in the sign of a zero (-0.0 stays -0.0), and the host sum into the `ParamSet` makes it +0.0 again, so the gradients of the set match the CPU for such values. A node that receives no contribution has zeros. A sum uses no sum kernel: its gradient adds the gradient of the result, stretched by a stride-0 layout, into the gradient of the operand.
- The gradient of a broadcast operand is a sum over the stretched axes with the Sum kernel, then a relabelling of the result to the operand's shape. The product rules read the saved operands from the tape, which are nodes, not copies.
- The two transposes of the matrix product rules are layouts of the same device memory. No operand is copied. They are accepted because the forward product accepted the operand.
- There are no view nodes: no reshape, permute, transpose, slice or broadcast of a tape value. Give a view to `input` or `param` instead, or broadcast through `binary`. A parameter is always copied whole from its host tensor, contiguous.
- Every `param` call copies the parameter and hashes its values for the staleness check on the host. A loop that builds a tape per step copies the parameters once per step, and the gradients once per step in the other direction. The gradients are read into host buffers that the context keeps between passes, up to 32 MiB.
- `Var` is the CPU tape's type. A `Var` carries no tape identity, so one from a tape of the same length or longer is not detected, as on the CPU.

Not supported on the tape, so not claimed: subtract, divide, mean, max, relu, gelu, layer norm, embedding, cross entropy, view nodes, batched products and every dtype but FP32. The calls that take an `op` answer `CudaError.Unsupported { op }`. The others have no tape call. Nothing falls back to the CPU. The operators are listed in [operators](operators.md) and [layers](layers.md).

## Unsupported requests

Each leaves `live()` unchanged. Except for the two allocation rows, each is refused before any device memory is allocated or written.

| Request | Result |
| --- | --- |
| A tensor made by another `CudaContext` | `CudaError.ForeignTensor` |
| `binary` with `.Sub`, `.Div` or any other op, `reduce` with `.Mean`, `.Max` or any other op | `CudaError.Unsupported { op }` |
| `matmul` with a rank above 2 (the CPU accepts batches) | `CudaError.UnsupportedLayout { op: .Matmul }` |
| `matmul` with an operand that is neither plain nor transposed, such as a broadcast with stride 0 | `CudaError.UnsupportedLayout { op: .Matmul }` |
| Shape errors: broadcast mismatch, bad or repeated axis, inner length, rank below 2, more than 4 GiB | The same `TensorError` as the CPU operator |
| A device that does not exist | `CudaError.NoDevice { index, status }` from `CudaContext.open` |
| Allocation refused by the driver or by `CudaContext.limit` | `CudaError.OutOfMemory { bytes, status }`. Status 0 means the limit. |
| Any other driver or cuBLAS status | `CudaError.Driver { call, status }`. The result is freed first. |
| A custom operator (`GradTape.custom`), which has no kernel. See [Extending](extending.md#4-which-devices-it-runs-on) | `CudaTape.custom(tape, devices)`: `TapeError.Unsupported { device: Cuda }` when the declaration lacks CUDA, otherwise `CudaError.Unsupported { op: .Custom }`. `cuda_supported()` lists the supported ops. |
| A tape call with an unsupported op, a `Var` out of range, an unknown parameter | `CudaError.Unsupported { op }`, `TapeError.UnknownVar`, `TapeError.UnknownParam`. Nothing is pushed. |
| `backward` with a bad seed, a stale parameter, a root with more than one element, or a tape of another context | `SeedShape`, `Stale { param }`, `NonScalarRoot { len }`, `CudaError.ForeignTensor`. No device work and no gradient is written. |

## Tolerances

When the sum is close to zero or its FP32 magnitude could reach 3e38,
the kernel checks whether changing the addition order could matter.
For finite inputs of peak magnitude `P` and length `n`, it uses the
conservative bound `4 n² 2^-53 P` for the difference between FP64 sums.
If the result might cross either boundary, the output thread replays
the group on the GPU in CPU order. It skips the replay if all partial
sums must be exact. Each FP32 term is a multiple of a common power of
two determined by the smallest nonzero exponent, bounded below by
2^-149. Every sum fits exactly when `n P` is at most 2^53 such units.
Very long groups with severe cancellation and a wide exponent range
can therefore take longer. No device-to-host fallback is used.

Fixed before the runs. Add and multiply must equal the CPU bit for bit, NaNs counted equal, because each result is one IEEE operation. A sum of `n` elements adds in FP64 in a different order than the CPU, and each side is within `n*2^-53*sum(|x|)` of the exact sum before one rounding to FP32. The check allows `2*n*2^-53*sum(|x|) + 2^-23*|cpu|` for a finite nonzero result, which is about one FP32 step for ordinary data. Infinities, NaNs and zeros (including the sign of -0.0) must match exactly. A matrix product sums k FP32 products in a different order than the CPU. Each side is within `k*u/(1-k*u) * sum(|a|*|b|)` of the exact value with `u = 2^-24`, so the check allows twice that bound for every element. Free device memory may drift by 64 MiB, because other processes share the GPU. The context's own byte count must be exact. Gradients and forward values of a graph are compared with the CPU tape on the same graph. Per element the difference may be `2*gamma*A + 2^-23*|cpu|`, with `gamma = L*u/(1-L*u)`, `u = 2^-24`. `A` is the CPU tape's own result with every parameter, input and seed replaced by its absolute value. Since the graph is built from sums and products, that is the sum of the absolute terms of the element. `L` is fixed per case, before the run, as the number of terms the case adds into one element plus slack (8 to 300, in the program). Infinities and NaNs must match bit for bit. A second `backward` must give exactly twice the first gradient, bit for bit, because the device is repeatable.

## Check

```powershell
pwsh -NoProfile -File verify/cuda-tensors.ps1
```

The check stages a [private test fixture](../verify/cuda-cache.blood.txt)
that can simulate a driver allocation refusal or report a failure after a
real free succeeds. It verifies the [cache bounds](memory.md#cuda-tensor-cache),
exact-size reuse alongside a live tensor, one retry after a flush, the first
free error on eviction, flush and close, and unchanged gradients on a failed
backward followed by a successful retry. A changing graph checks the 32 MiB
host staging limit including buffers left by earlier passes. These cases test error handling.
Physical device failure remains untested.

It needs an NVIDIA GPU and fails with a message without one. It builds a program against the CUDA sources, runs 228 cases including comparisons with the CPU operators and tape, and writes `raw.txt` and `results.json` to a new folder in `runs/`. On the machine below the program runs in 0.5 s and the whole script, with the compile, takes about 9 s. The record has the revision, GPU, driver, compute capability, toolchain, program and library hashes, tolerances and the dispatch per case (`add_f32`, `mul_f32`, `sum_f32`, `loss_f32`, `cublasSgemm_v2`, or `none`). A backward case lists the kernels it launched, as `backward+add_f32+...`. A case passes only if `launched` counted the launch, so a result computed on the CPU and uploaded fails. Cases that fail before a launch or have an empty result are `none`. The script also refuses to start when the GPU load is 40% or more, and names a missing driver or CUDA toolkit. It measures no timings except the run total and must not be quoted as a benchmark. Run it alone on the GPU.

The scalar tests verify the actual grid size, the 65,535 through 65,537
boundary, a 512×512 full-mantissa sum, strided fallback, signed zero and
opposite infinities. Two cancellation cases add 2^24, 1 and −2^24 within
a lane and across blocks. Both return exactly 1 in 32 successive launches. Two further cases with
2^54, −2^54 and 1 distinguish zero from one when regrouping terms.

Cases of the operators: full-mantissa sums at every block size from 32 to 1024 threads and a cancelling sum, a tensor of another context, contiguous, transposed, sliced, stride-0 and broadcast inputs, scalars, odd and empty shapes, 129 and 1,000,003 elements, NaN, infinities and signed zeros, the refusals above, 100 repeated round trips, 200 operator cycles with exact accounting, results written into blocks reused from the cache, 100 block sizes passing through the cache, a missing device, and an allocation refused by the limit and by the driver. A tape case checks that a gradient of -0.0 inputs reads +0.0 in the set, as on the CPU, and that two sign flips inside one lane of the parameter digest are still `Stale`.

Cases of the tape: 25 graphs, each with its forward value, its gradients against the CPU tape, a second pass that must double them exactly and the return of every byte. They cover a parameter used twice by add and mul, broadcast of a row, a leading axis and a middle axis, sums with and without kept axes, an empty operand, 5000 elements summed into one gradient, constants that are transposed, sliced and broadcast, the same parameter uploaded twice, products of every supported layout (transposed, sliced, outer, empty inner axis, 128 by 256 by 64, a parameter by itself, a chain of two products) and a linear model with a transposed batch. Then five training steps against the CPU loop (weights within 2^-16), every refusal of the tape with its proof of no launch, no allocation and no gradient (including a stale or unknown parameter under a budget of zero extra bytes, and an edit outside the root's graph that is not refused), constants, and backward under budgets that make it fail (at least 4 times required, 24 on the recorded run), each followed by an exact return of memory. A missing device is covered by the context cases: `open(1)` and `open(2^32)` are `NoDevice`.

## Measuring

For #98 the benchmark also times `sum_all`, a reduction of the resident
`z` over both axes with 100 calls per window. It has the same geometry
as the loss sum and isolates the reduction from the preceding multiply.
Use the same two warmups and five samples as below. Compare medians of
time per call. Keep the original forward case including the square and
transfers, the exact scalar check on these lattice inputs, the dispatch
count, the six input hashes and every raw window before and after.

```powershell
pwsh -NoProfile -File verify/cuda-tensors-benchmark.ps1
```

Not part of CI and not a check. It writes the raw timing windows (`windows.csv`), the kernel launches of one device call per case (`dispatch.csv`), the context's bytes and the driver's free memory at each point (`memory.csv`) and the hardware record (GPU, clocks, power and temperature before and after, driver, toolkit, CPU, revision, program hashes) to a new folder in `runs/`. It prints no ratio. The cases are upload, download, add with a broadcast row, multiply, sum over axis 0, matrix product, the forward pass and the backward pass, on a small (64 by 128 by 128) and a large (512 by 1024 by 512) linear model, each against the CPU operator or the CPU tape on the same data. There are 2 warmup and 5 sample windows per case and variant, alternating which variant goes first. A window starts with `Cuda.sync(0)` and ends with one, and its status is checked, around `now_ns`. The device forward case includes the copy of the parameters and the batch, the device backward case includes reading the gradients back, and the transfer cases include the copy (the CPU variant is a host copy). The program asserts before timing that `z` is bit-identical and that the loss and gradients agree. It fails if the GPU is busy, another bloodtorch process runs, or the device bytes are not returned. Run it alone on a quiet machine. A timing from this script is a measurement of one window set on one machine. A median or a ratio made from it is an estimate and must say so.

## Evidence

Before the later cancellation and overflow safeguards, the [#98 profile](../benchmarks/cuda-loss-98/README.md) records the
resident scalar sum and complete forward pass before and after splitting
the reduction, including a noisy repeat.

Verified on one RTX 3090 (sm_86), driver 621.14, CUDA 13 toolchain, device index 0. All 228 cases passed with zero live bytes at close. See the folder the script writes. Nine hand mutations of the tape in a scratch copy (swapped operands of the product rule, a matrix product without its transpose, gradients for constants, no edit-count check, no cleanup, no accumulation, no sum rule, no unbroadcast, no seed check) were each caught.

The [v0.5-era CPU and CUDA tape comparison](../benchmarks/cuda-tensors/README.md) used the earlier implementation. The [#87–#90 v2 results](../benchmarks/pytorch-comparison-87-90/README.md) and [two v3 runs at d5e579f](../benchmarks/pytorch-comparison-91-101/README.md) compare the CUDA linear model with PyTorch. In v3 the large forward pass took 0.587 ms in both runs, faster than PyTorch's library. The large backward took 0.880 and 0.925 ms, 1.70× and 1.60× the library time. The small backward was faster in both runs, with a 3.40× spread between round medians in [run 2](../benchmarks/pytorch-comparison-91-101/run-2/report.csv). Calls still synchronize to report errors. These measurements include transfers and do not isolate the cost of waiting.

Unverified:

- A fresh comparison of CUDA tensors with the CPU tape at the v3 revision.
- Writes past the end of a result. The driver pads allocations, so a one-element overrun is invisible to this check. It needs `compute-sanitizer`, which the toolkit here lacks.
- The busy-GPU refusal of the scripts: it was not triggered.
- Any other GPU, driver or device index other than 0 and the missing device 1.
- Real launch, copy, cuBLAS and free failures, and physical memory exhaustion. On Windows (WDDM) a 4 GiB request succeeded with less than 4 GiB free. The suite exercises the context limit, a real impossible-size refusal, and injected allocation and free statuses.
- Concurrent use of one context or one tape from several threads.
- Training a model beyond the five-step linear loop. Layer norm, GELU, softmax, embedding and attention have no CUDA tape rule and are unverified on CUDA.
- A tape of a closed context that a new context reused.
