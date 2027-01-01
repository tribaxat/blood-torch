# Conformance suite on an RTX 3090 with the second derivation of the update (#55)

One run of `verify/conformance.ps1 -Gpu` on one GeForce RTX 3090, with the limits of the [second derivation](../../docs/conformance.md#second-derivation-the-update-of-a-mixed-run) pinned in commit `d8558b0` before the run. It supersedes the [first record](../conformance-55/README.md) (revision `e7abb9f`, limits of `061e275`), which stays as it was. **This derivation was written after the first run was seen.** It takes no value from that run, but it is not a prediction made without it, and the update comparison changed because that run showed the first one wrong.

**Result: all 201 measures pass for FP32, BF16 and FP16, including the update of the weights. 20 of the 158 cases fail, for BF16 and FP16, and they are the same 20 counterexamples that did not refuse in the first record.** The script exits with 1 for BF16 and FP16. No limit was changed after the run, and no counterexample was removed.

## Run

| Item | Value |
| --- | --- |
| Revision | `d8558b0c5d0e43b2802ba71c41e0e5bfbaf5ed18`, clean checkout (`dirty: false` in [results.json](results.json)) |
| Limits | `Limits.for_dtype`, `update_dx`, `update_bound` and `update_from_moments` of [conformance.blood](../../conformance.blood) at that revision. The first-derivation limits for the other quantities are unchanged; the FP32 limits, cases and counts are unchanged |
| GPU and driver | NVIDIA GeForce RTX 3090, 24576 MiB, compute capability 8.6, driver 621.14, device index 0, the `gpu` lock held during the run |
| Host | AMD Ryzen 7 5700X, Windows 11 Pro, CUDA 13 toolkit of `.tools/cu13`, blood 0.0.25 |
| Program | `verify/conformance-cuda.blood.txt`, SHA-256 `AD0B039391D96C3160891217E7A6671AE90778187946A43B96841E6F03318723` |
| Harness | `conformance.blood`, SHA-256 `EE3716359D7E6BA98097C2FBBB30F4E08B48F140748A60ABF255073856EE657B` |
| Exit code | 1 (the script printed the 20 failed cases, after writing the files) |
| Measured time | none |

```powershell
pwsh -NoProfile -File verify/conformance.ps1          # 20 CPU tests: executed=20 passed=20 failed=0
pwsh -NoProfile -File verify/conformance.ps1 -Gpu     # alone, gpu lock held: the run in this folder
```

Files: [raw.txt](raw.txt) is the output of the program, one `measure`, `case` or `info` line each, and [results.json](results.json) is written by the script. SHA-256: `raw.txt` `909e428587bcae9f993f6b72356b08da225aed3ffdb0f2325740744cab982f6f`, `results.json` `f7a8195ee052dd9b8276047e9778418729b27b4aeed5c6d3f9a6d0a61dddb7b9`. Neither holds a local path or a user name.

## Result per dtype

Counts from [raw.txt](raw.txt) (and the script's own `per_dtype` count, which agreed with the counts fixed in the script before the run):

| Dtype | Measures | Cases | Failed measures | Failed cases |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 63 | 50 | 0 | 0 |
| BF16 | 69 | 57 | 0 | 9 |
| FP16 | 69 | 51 | 0 | 11 |

Worst value over the six update comparisons of each quantity (one update in whole, split in two and split in four chunks, the second step, the small weight scale and the step after a file reload), relative to the largest reference value, against the pinned bound:

| Quantity | BF16 worst | BF16 bound | FP16 worst | FP16 bound | FP32 worst (bound) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inference logits, score (FP32 graph) | 1.8e-7, 2.1e-8 | 1e-4 | 1.8e-7, 2.1e-8 | 1e-4 | 1.8e-7, 2.1e-8 (1e-4) |
| Loss | 7.8e-6 | 0.0125 | 9.7e-7 | 0.0015625 | 1.1e-7 (1e-4) |
| Gradient norm, clip factor | 1.4e-4 | 0.0703125 | 2.7e-5 | 0.0087890625 | 2.8e-7, 3.1e-7 (1e-3) |
| Gradient | 1.9e-3 | 0.0703125 | 2.1e-4 | 0.0087890625 | 4.7e-7 (1e-3) |
| First moment | 1.8e-3 | 0.140625 | 2.0e-4 | 0.017578125 | 6.7e-7 (1e-3) |
| Second moment | 1.7e-3 | 0.28125 | 2.3e-4 | 0.03515625 | 1.1e-6 (2e-3) |
| Weights after the step (absolute difference of the largest element, not relative; the ratio to the largest weight is `relative_to_scale` in raw.txt) | 0.0040 | 0.0050 (0.004 + 1e-3) | 0.0027 (at the small scale) | 0.0043 (at the small scale) | 1.7e-5 (1e-3) |
| **Update, element by element** | inside every limit of the six lines | floor 2.1e-5 plus rate times min(L dx, 2 K_n) | inside every limit of the six lines | same form | 2.1e-3 (1e-2) |
| **Update from the device's own moments** (new line, mixed dtypes only) | 7.4e-6 | 1e-2 | 3.6e-6 | 1e-2 | not run |
| Replay loss against the CPU | 9.2e-7 | 0.0125 | 5.5e-7 | 0.0015625 | 4.6e-8 (1e-4) |
| Next loss after a reload from a file | 7.2e-6 | 0.0125 | 2.1e-7 | 0.0015625 | 7.0e-8 (1e-4) |
| Repeated row, changed padding ids | 0 | 1e-6 | 1.1e-7 | 1e-6 | 1.1e-7 (1e-6) |

The quantities other than the update have the same limits as in the [first record](../conformance-55/README.md) and the same worst values to two digits, so they are 30 to 10,000 times inside their limits. The weight difference of 0.0040 in BF16 equals twice the rate, the size of a sign flip of one step, which the cap of the update limit and the weights bound (abs 0.004) both allow.

**What the update lines show and do not show.** The line `update` of each of the 12 mixed updates passes: the difference of every one of the 20,992 weights is at most its own limit. The line reports the element that is closest to, or furthest beyond, its limit in absolute terms (the largest `difference - limit`), which for this data is an element with a tight limit and an error near zero (worst difference 0 to 3.7e-9 against limits near 2.1e-5). It is therefore **not** a measure of how close the loose elements (near-zero gradients with a limit of 0.004) came to theirs. The suite does not print that, so this record cannot say it. The passing of the line is the result: each element is inside its own limit. The stage line `update from its own moments` passes at 7.4e-6 of the delta's scale against 1e-2, so the device's own step matches a CPU recomputation from its moments, and the no-decay and half-rate controls against that stage are all refused (24 of 24).

## Failures: 20 counterexamples that do not refuse

The 20 failed lines are the same cases that failed in the [first record](../conformance-55/README.md): a control whose premise is that a bound of another format refuses a mixed result. They stay in the suite, they were not edited, and they fail because the actual error of the mixed run is inside the other bound.

| Control | BF16 | FP16 |
| --- | ---: | ---: |
| The FP16 gradient bound refuses a BF16 gradient | 6 of 6 updates do not refuse | not run |
| The FP32 gradient bound refuses a mixed gradient | 1 of 6 (small weights) does not refuse | 6 of 6 do not refuse |
| The FP32 weights bound refuses a mixed update | 2 of 6 (second step, step after the reload) | 5 of 6 (all but the small scale) |

The [second derivation](../../docs/conformance.md#second-derivation-the-update-of-a-mixed-run) says why they could not be promised: a worst-case bound `k * eps` refuses another format only when the actual error is a large enough fraction of its own worst case, and the actual error of a gradient here is about 3 percent of the worst case for both formats (1.9e-3 of 0.0703 and 2.1e-4 of 0.00879). A sound bound that is tighter than the worst case needs the sum of the absolute values of the terms of each gradient element, which the CPU reference does not compute. The lines that compare a mixed run with a wrong reference all refuse: a reference without row 3, stale weights (no move at all), no weight decay and half the rate (48 of 48 in both dtypes).

## What this shows and does not show

- Shown: the update of BF16 and FP16 is inside a sound element-wise limit, with no element left out, for one update in whole and split in two and four chunks, for a later step, for a quarter-scale weight set and after a reload from a CPU file. Every other quantity of the first record is unchanged and still inside its limit.
- Not shown: that the limits are tight; that the 20 counterexamples can be made to refuse by any bound that is sound for a general model (the derivation says they cannot be promised); how close the loose elements came to their limits; a larger model, another seed or another GPU; timing. One layer of width 32, one seed, `GPT.init(17)` and one GPU.
- The script's exit code is 1 while these 20 cases fail. CI has no GPU and runs only the 20 CPU tests, which pass.
