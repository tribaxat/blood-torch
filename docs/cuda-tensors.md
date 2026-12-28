# CUDA tensors

This API is unreleased. It lives in [gpu/tensor_cuda.blood](../gpu/tensor_cuda.blood) and is part of the CUDA build only. The root package, the CPU worker and `Tensor.to(.Cuda { .. })` are unchanged: the root still answers `UnavailableDevice`, because it links no accelerator. Device code never falls back to the CPU. Gradients on CUDA are not implemented. The tape records CPU tensors only.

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

## Ownership and transfer

- `CudaContext` owns the primary context of one device, a cuBLAS handle and the kernel module. It counts the device bytes it allocated (`live()`). Close it after releasing every tensor. `launched(op)` counts its successful launches of the Add, Mul and Sum kernels and of cuBLAS (Matmul). A tensor belongs to the context that made it: any call that gets another context's tensor is `CudaError.ForeignTensor` and changes nothing. A tensor of a closed context is not detected once a new context reuses its identity.
- `CudaTensor` is the sole owner of one device allocation. It has no destructor: call `CudaTensor.release(mut c, move t)`. Forgetting leaves `live()` above zero.
- `upload(mut c, view)` copies the whole storage behind a `TensorView` and keeps its layout, so a transposed, sliced or broadcast view stays one on the device. A slice therefore uploads its parent's storage. The device copy is a snapshot: later host writes are not visible.
- `download(c, t)` returns new contiguous host storage in row-major order. A tensor that already is row-major from offset 0 (every operator result) is adopted without a second copy. Other layouts are gathered like `to_tensor`.
- `zeros(mut c, shape, dtype)` allocates and clears. Results of operators are new contiguous tensors at offset 0.
- Every transfer and operator waits for the device, so a failure belongs to the call that caused it.

## Supported subset

| Operation | Call | Rules |
| --- | --- | --- |
| Add, multiply | `binary(mut c, a, b, .Add \| .Mul)` | NumPy broadcasting, any rank up to 8, any strides and offset. One thread per result element. Bit-identical to the CPU. |
| Sum | `reduce(mut c, a, axes, keep, .Sum)` | Any set of axes, any layout. One block per result: threads add strided parts in FP64, the parts are added in a fixed tree, and the total is rounded once to FP32. The order is fixed, so a run repeats exactly, but it differs from the CPU, so the result is within the bound under Tolerances, not bit-identical. A sum over an empty axis is +0.0. A sum with very few results runs on few blocks. |
| Matrix product | `matmul(mut c, a, b)` | Rank 2, FP32, cuBLAS `Sgemm`. Each operand must be a plain or a transposed matrix, which includes slices of a larger matrix. |

Only FP32 exists. `zeros` with another dtype is `TensorError.UnsupportedDType`.

## Unsupported requests

Each is refused before any device memory is allocated or written, and leaves `live()` unchanged.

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

## Tolerances

Fixed before the runs. Add and multiply must equal the CPU bit for bit, NaNs counted equal, because each result is one IEEE operation. A sum of `n` elements adds in FP64 in a different order than the CPU, and each side is within `n*2^-53*sum(|x|)` of the exact sum before one rounding to FP32. The check allows `2*n*2^-53*sum(|x|) + 2^-23*|cpu|` for a finite nonzero result, which is about one FP32 step for ordinary data. Infinities, NaNs and zeros (including the sign of -0.0) must match exactly. A matrix product sums k FP32 products in a different order than the CPU. Each side is within `k*u/(1-k*u) * sum(|a|*|b|)` of the exact value with `u = 2^-24`, so the check allows twice that bound for every element. Free device memory may drift by 64 MiB, because other processes share the GPU. The context's own byte count must be exact.

## Check

```powershell
pwsh -NoProfile -File verify/cuda-tensors.ps1
```

It needs an NVIDIA GPU and fails with a message without one. It builds a program against the CUDA sources, compares about 100 cases with the CPU operators and writes `raw.txt` and `results.json` to a new folder in `runs/`. The record has the revision, GPU, driver, compute capability, toolchain, program hash, tolerances and the dispatch per case (`add_f32`, `mul_f32`, `sum_f32`, `cublasSgemm_v2`, or `none`). A case passes only if `launched` counted the launch, so a result computed on the CPU and uploaded fails. Cases that fail before a launch or have an empty result are `none`. The script also refuses to start when the GPU load is 40% or more, and names a missing driver or CUDA toolkit. It measures no timings except the run total and must not be quoted as a benchmark. Run it alone on the GPU.

Cases: full-mantissa sums at every block size from 32 to 1024 threads and a cancelling sum, a tensor of another context, contiguous, transposed, sliced, stride-0 and broadcast inputs, scalars, odd and empty shapes, 129 and 1,000,003 elements, NaN, infinities and signed zeros, the refusals above, 100 repeated round trips, 200 operator cycles with exact accounting, a missing device, and an allocation refused by the limit and by the driver.

## Evidence

Verified on one RTX 3090 (sm_86), driver 621.14, CUDA 13 toolchain, device index 0. See the folder the script writes.

Unverified:

- Writes past the end of a result. The driver pads allocations, so a one-element overrun is invisible to this check. It needs `compute-sanitizer`, which the toolkit here lacks.
- The busy-GPU refusal of the script: it was not triggered.
- Any other GPU, driver or device index other than 0 and the missing device 1.
- A real driver failure after the result was allocated (launch, copy or cuBLAS status): the cleanup in that path was not triggered. On Windows (WDDM) a 4 GiB request succeeded with less than 4 GiB free, so memory exhaustion was not reproduced. Only an impossible size (status 2) and the context limit were exercised.
- `Driver` errors.
- Concurrent use of one context from several threads.
- Any operation not listed above, including all of backward.

## For gradients

Part B adds the backward operators on top of these tensors. The kernel parameter block and layout handling are shared by strided kernels, so a backward kernel can reuse `cuda_walk`. Nothing in this API records a tape.
