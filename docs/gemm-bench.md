# BF16 matrix product timing

[#135](https://github.com/tribaxat/blood-torch/issues/135) asks whether tensor-core `cublasGemmEx` beats `cublasSgemm` at the matrix shapes of a 1B model. This page is the protocol. It changes no library code: the FP32 default of [precision](precision.md) stays, and the weights and activations are not stored in BF16. The measurement is recorded in [benchmarks/gemm](../benchmarks/gemm/README.md).

## What is timed

[`verify/gemm_bench.ps1`](../verify/gemm_bench.ps1) builds [`gemm_bench.blood.txt`](../verify/gemm_bench.blood.txt) next to `gpu/cuda.blood` and times plain row-major products C[m,n] = A[m,k] × B[k,n] of 2048×4096×1024 and 2048×2048×2048, with no transposes.

| Variant | Call | Types |
| --- | --- | --- |
| `fp32` | `cublasSgemm_v2`, the default math mode | FP32 in, FP32 out, no TF32 |
| `bf16` | `cublasGemmEx`, `CUBLAS_COMPUTE_32F`, `CUBLAS_GEMM_DEFAULT` | BF16 A and B, FP32 C, FP32 accumulate |

- The data is synthetic and uniform in [-1, 1). The FP32 operands are the BF16 values widened, so both variants multiply the same numbers.
- Before timing, the program downloads both results of each shape and stops unless they agree within 1e-4 of the largest value. Both sum in FP32, so a larger difference means a wrong call, not rounding.
- A window is 50 back-to-back calls between two CUDA events, after a stream synchronization. There are 3 warm-up and 15 sample windows per variant and shape. The variants alternate window by window, so drift in clocks or temperature reaches both.
- `nvidia-smi` samples the SM clock, power and temperature every 250 ms while the program runs.

The BF16 operands are uploaded once and stay on the device. Casting activations to BF16 on every call is not part of the time, so a ratio from here is an upper bound for what a training step gains.

## Run

On an idle machine with the CUDA 13 toolkit in `.tools/cu13` or `BLOODTORCH_CUDA`, and no other GPU job:

```powershell
pwsh -NoProfile -File verify/gemm_bench.ps1
```

The script refuses when a BloodTorch process runs or the GPU shows 40% utilization or more. It writes a new folder in `runs/` with `raw.txt`, `windows.csv`, `clocks.csv`, `checks.csv` and `results.json`, which holds the driver, the clocks, the revision and whether the checkout was clean. `-Smoke` marks the record as a smoke run, which is never evidence. `-Summary <folder>` prints medians and the ratio, and calls the ratio an estimate. The first record is in `benchmarks/gemm/`. Copy a new folder into a new directory with a README by hand, as for [earlier records](../benchmarks/AGENTS.md).

## Record check

The script validates its own record, and `-Validate <folder>` checks one later. A record is rejected when it lacks:

- the driver version or the GPU name,
- the maximum SM clock or any sampled SM clock,
- 3 warm-up and 15 sample windows with positive times for each variant and shape.

`-SelfTest` needs no GPU. It accepts one complete synthetic record and rejects nine others, each for the stated reason: no driver, no clock samples, no maximum clock, no BF16 rows, one window short, zero times, text instead of times, no windows file and no raw file.

## What the record must say

- The speed ratio per shape, with its spread over the sample windows, as an estimate.
- What the ratio would mean for the run time of [#139](https://github.com/tribaxat/blood-torch/issues/139), as an estimate that lists its assumptions. The matrix products are only part of a step, so the step gain is smaller than the product gain.
- Whether the ratio justifies a separate issue for an opt-in BF16 product mode.
- One device, one driver and one run unless more were made. The RTX 3090 tensor rate quoted by secondary sources is not verified by this protocol.
