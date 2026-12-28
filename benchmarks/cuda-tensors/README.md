# CUDA tensors and backward against the CPU, issue 33

Device operators and the device tape ([`gpu/tensor_cuda.blood`](../../gpu/tensor_cuda.blood), [`gpu/tensor_cuda_tape.blood`](../../gpu/tensor_cuda_tape.blood)) against the CPU operators and the CPU tape on the same fixtures. The model is `z = x*w + b` and `loss = sum(z*z)`, with `x` B by K, `w` K by N and `b` of length N. The protocol is in [`verify/cuda-tensors-benchmark.blood.txt`](../../verify/cuda-tensors-benchmark.blood.txt) and [CUDA tensors](../../docs/cuda-tensors.md#measuring). It was committed in revision `ce7c18a` before this run.

## Result

The device is faster at the large size and slower at the small one. Every device call waits for its kernel, so a call costs about 20 to 30 µs even when the work is tiny. The device tape is 8.1 times as fast as the CPU tape for backward at the large size, and 3.1 times as slow at the small size.

The figures are estimates: medians of 5 sample windows per case, after 2 warm-up windows, in µs per call, from [`windows.csv`](windows.csv) of one run. The ratios are made from those medians. The CPU runs on one thread.

| Case | Small, CPU | Small, CUDA | Large, CPU | Large, CUDA | Large, CPU / CUDA |
| --- | --- | --- | --- | --- | --- |
| Add with broadcasting | 2.96 | 25.16 | 215.5 | 31.1 | 6.9 |
| Multiply | 2.94 | 23.32 | 216.4 | 34.2 | 6.3 |
| Sum over axis 0 | 4.49 | 26.60 | 184.6 | 41.2 | 4.5 |
| Matrix product | 112.8 | 28.2 | 27269 | 72.9 | 374 |
| Forward of the tape | 139.1 | 157.8 | 28789 | 2075.6 | 13.9 |
| Backward of the tape | 146.0 | 458.2 | 30456 | 3750.3 | 8.1 |
| Upload (CPU: a host copy) | 0.85 | 15.39 | 347.4 | 490.7 | |
| Download (CPU: a host copy) | 0.68 | 22.68 | 152.0 | 262.2 | |

Small is B 64, K 128 and N 128. Large is B 512, K 1024 and N 512. The device forward includes copying the parameters and the batch to the device. The device backward includes reading the gradients back. The operator cases use tensors already on the device, and their result is freed inside the window.

[`dispatch.csv`](dispatch.csv) gives the kernel launches of one device call per case. For example, one backward runs 7 add kernels, 2 multiply kernels, 1 sum kernel and 1 cuBLAS product. [`memory.csv`](memory.csv) gives the context's live bytes and the driver's free memory at each point.

Before timing, the program checked that `z` equals the CPU bit for bit, that the loss agrees within 1e-5 relative, and that both gradients agree within 1e-4 of the largest CPU gradient. The qualification of the operators is [`verify/cuda-tensors.ps1`](../../verify/cuda-tensors.ps1): 179 cases, none failed.

## Conditions

From [`results.json`](results.json): revision `ce7c18a09640167179beec43e1aeed203862c4c8`, clean checkout. NVIDIA GeForce RTX 3090 (24576 MiB, compute capability 8.6), driver 621.14, CUDA 13 toolkit. AMD Ryzen 7 5700X, 16 logical cores, 64 GiB, Windows 11 (NT 10.0.26300), Blood 0.0.25, clang 23.1.8, `blood build --release`. PTX for `sm_86` is assembled by the driver. FP32 throughout. The GPU utilization was 0% in four samples before the run and the CPU load was 6%. The run took 3.4 s. The raw program output is in [`raw.txt`](raw.txt).

The timing boundary is a checked `Cuda.sync(0)`, the clock, the calls of one window, another `Cuda.sync(0)` and the clock.

`results.json` is the script's output with one change: the list of other programs that held a GPU context is replaced by its count, 27, because it named the machine's programs and their paths. These were desktop programs. No other BloodTorch or CUDA compute program was running. The scripts now record only the count.

## Limits

- One machine and one run.
- The large CPU backward has one slow window, 45.6 ms against a median of 30.5 ms. The large CPU add and multiply also have one slow window each. All windows are kept.
- The device tape covers add, multiply, sum and rank 2 products only. A GPT does not run on it yet.
- Every device call waits for its kernel. That makes errors precise, but it costs the small sizes most of their time. Streams without a wait per call were not tried.
- Each `CudaTape.param` copies the parameter whole, and backward adds every gradient into a zero buffer with an extra add kernel.

## Repeat

```powershell
pwsh -NoProfile -File verify/cuda-tensors-benchmark.ps1
```

It needs an NVIDIA GPU and refuses to start when the GPU is busy. It writes a new folder in `runs/` and makes no claim itself.
