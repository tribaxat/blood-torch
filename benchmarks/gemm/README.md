# FP32 and BF16 matrix products at the 1B shapes

One run of [`verify/gemm_bench.ps1`](../../verify/gemm_bench.ps1) for [#135](https://github.com/tribaxat/blood-torch/issues/135), protocol in [gemm-bench.md](../../docs/gemm-bench.md). It times `cublasSgemm_v2` (FP32, no TF32) against `cublasGemmEx` (BF16 A and B, FP32 accumulate and output) on one RTX 3090. It changes no library code.

## Result

Median of 15 sample windows of 50 back-to-back calls, per call. The spread is the paired fp32/bf16 ratio of the windows measured one after the other. Both are estimates from one run.

| Shape (m x k x n) | FP32 | BF16 | Ratio fp32/bf16 (range) |
| --- | ---: | ---: | ---: |
| 2048x4096x1024 | 868,823 ns (19.8 TFLOPS) | 319,201 ns (53.8 TFLOPS) | 2.72 (2.60 to 2.77 paired, median 2.69) |
| 2048x2048x2048 | 783,811 ns (21.9 TFLOPS) | 309,289 ns (55.5 TFLOPS) | 2.53 (2.41 to 2.58 paired, median 2.53) |

The ratio of the medians and the median of the paired ratios differ by up to 0.03. The slowest windows were 837,775 ns (FP32, second shape, 7% above its median) and 338,166 ns (BF16, first shape, 6% above). Every other window lies within 4% of its median. The windows are in [windows.csv](windows.csv).

Before timing, the program compared both products: the largest differences were 9.5e-5 (largest value 56.48) and 1.2e-4 (largest value 77.14), inside the 1e-4 of the largest value that the guard allows ([checks.csv](checks.csv)). The BF16 operands are the same numbers as the FP32 ones, so this shows that the call is right. It says nothing about training quality with BF16 weights or activations.

## Environment

All of it is in [results.json](results.json). Revision `3f183a68b259643807ccdfcf006b53ef21b81c69` (the tip of `main` when the branch was made), checkout clean. NVIDIA GeForce RTX 3090, 24,576 MiB, compute capability 8.6, driver 621.14, power limit 350 W, CUDA 13 toolkit (`cu13`). AMD Ryzen 7 5700X, Windows 10.0.26300, Blood 0.0.25. The idle guard passed (GPU load 4, 0, 3, 0 percent before the run); 28 other processes held a GPU context, as a count only. Run time 2.8 s.

Clocks ([clocks.csv](clocks.csv), one sample every 250 ms, 16 samples): the SM clock idled at 210 MHz and was 1500 to 1635 MHz while the windows ran (maximum 2130 MHz), with power rising to about 317 W and temperature to 60 C. Two samples at 1725 MHz and one at 1920 MHz belong to the start and the end of the run. The card ran at about 75% of its maximum clock near its power limit, so both variants were measured under the same throttled clocks. An FP32 run on a cooler or uncapped card could be faster. Because the variants alternate window by window, both saw the same drift.

## Estimate for #139

Assumptions, none of them measured here: about 1,000 tokens/s and 11.5 days for 1B tokens at FP32, the extrapolation in #139 itself; 6 FLOPs per parameter per token, so 1.276e9 parameters need about 7.65 GFLOP per token; the products run at the FP32 rate measured here (about 20 to 22 TFLOPS) and at the BF16 rate of 2.5 to 2.7 times that.

At 1,000 tokens/s the model does about 7.65 TFLOPS. If every FLOP ran at the measured FP32 product rate, the products would need at least about 36% of a step. The share `f` of a step spent in these products is therefore at least about 0.36, and 1 at most. With a product speed-up of 2.6, the step gain is 1 / ((1 - f) + f / 2.6):

| Share of the step in products | Step speed-up | Run time from 11.5 days |
| --- | ---: | ---: |
| 0.4 | 1.33 | about 8.7 days |
| 0.6 | 1.59 | about 7.3 days |
| 0.8 | 1.97 | about 5.8 days |
| 1.0 (upper bound) | 2.6 | about 4.4 days |

This is an upper bound for the products only. It leaves out casting activations and gradients to BF16 on every call, BF16 storage, everything outside the products, the same 2.6 holding for the other matrix shapes of the model (transposed products, the attention batches and the vocabulary projection were not timed) and the quality effect of BF16 rounding. Closed #14 measured a naive BF16 kernel 29% slower than FP32 on a small model; this run shows that the cuBLAS tensor-core path is a different case.

## Decision

A follow-up issue for an opt-in BF16 GEMM mode is justified: the tensor-core product is about 2.5 to 2.7 times faster at both shapes, and even the lowest share still estimated above (0.4) saves about 2.8 days of 11.5. The issue should first time a real step with casts included, time the transposed and batched shapes, and check held-out loss against FP32, before anything changes in the default. This record does not open it, and the FP32 default is unchanged.

## Limits

One device, one driver, one run of 2.8 s, one data distribution (uniform in [-1, 1)), the row-major no-transpose product only. The 3090 tensor rate from secondary sources is not verified by this record beyond the 53.8 and 55.5 TFLOPS above.

## Files and repeat

[results.json](results.json), [windows.csv](windows.csv), [clocks.csv](clocks.csv), [checks.csv](checks.csv), [raw.txt](raw.txt): the files of the run folder as written. The build folder of the run (`app/`, with the program copy and the cuBLAS import library) is not kept; the program is [gemm_bench.blood.txt](../../verify/gemm_bench.blood.txt), SHA-256 in `results.json`. Check with `pwsh -NoProfile -File verify/gemm_bench.ps1 -Validate benchmarks/gemm`. Repeat on an idle machine with `pwsh -NoProfile -File verify/gemm_bench.ps1`, then `-Summary <folder>`. The console output is not kept.
