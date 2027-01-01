# Conformance suite on an RTX 3090 after the second derivation (#55)

One run of `verify/conformance.ps1 -Gpu` on one GeForce RTX 3090, after the [second derivation](../../docs/conformance.md#second-derivation-the-update). It replaces the update limit and the controls of the [first record](../conformance-55/README.md), which is kept and labelled superseded. **All three dtypes pass:** FP32 63 measures and 50 cases (unchanged), BF16 63 measures and 45 cases, FP16 63 measures and 45 cases, no failed line. The limits of every other quantity are the ones pinned before the first record and were not changed. The case count of 45 was derived from the fixture before this run (9 + 6 * 6), not read from it.

## Run

| Item | Value |
| --- | --- |
| Revision | `d98b0882bf4eda4ef8b93bb981b0b018b2200da9`, clean checkout (`dirty: false` in [results.json](results.json)). The derivation is in the parent commit `fdf5ef8`, before any run of this fixture |
| Limits | `Limits.for_dtype` of `fdf5ef8` (the first record's limits, with `update_later` removed and the update at the FP32 bound) |
| GPU and driver | NVIDIA GeForce RTX 3090, 24576 MiB, compute capability 8.6, driver 621.14, device index 0, the `gpu` lock held |
| Host | AMD Ryzen 7 5700X, Windows 11 Pro, CUDA 13 toolkit of `.tools/cu13`, blood 0.0.25 |
| Program | `verify/conformance-cuda.blood.txt`, SHA-256 `90DB11A50BFEF8DD3946403E50FCAFA363DA1DBC101EBCCFC14E07D685BB2313` |
| Harness | `conformance.blood`, SHA-256 `AC2359720BAE70F8C81180513AB2ABD7A0018E92B0DACF52636527141C94624F` |
| Exit code | 0 |
| Measured time | none |
| Earlier runs of this fixture | none. This is the only run of the fixture at `d98b088` and the first since `fdf5ef8` |

```powershell
pwsh -NoProfile -File verify/conformance.ps1          # 18 CPU tests: executed=18 passed=18 failed=0
pwsh -NoProfile -File verify/conformance.ps1 -Gpu     # alone, gpu lock held: the run in this folder
```

Files: [raw.txt](raw.txt) (one `measure`, `case` or `info` line each, CRLF line ends of the console) and [results.json](results.json). SHA-256: `raw.txt` `e108a661b7d187c4a761e2b0e48a850ed9f825b967253df6c991f5142a682cc8`, `results.json` `c8fcf7298d3dfec14e97b4dcb61e4d4af57b7037522cd669245af79141c2fdc3`. Neither holds a local path or a user name.

## What changed against the first record

- The update of BF16 and FP16 is compared with the CPU's AdamW applied to the gradient the device used (read back from its first moment), from the same state, at the FP32 bound of 1e-2 of the delta's scale, for all steps and all elements. The sign test and the elements it left out are gone.
- The counterexamples that compared a mixed run with another format's bound or with the FP32 bounds are dropped, because a worst-case bound that is 30 to 10,000 times wider than the error cannot separate them. Each mixed update keeps a reference without row 3, the weights of the step before, no decay and half the rate, and adds a reference gradient of twice the size. The FP32 controls are unchanged and unconditional.
- The weights bound states its step range (steps 1 to 3 of the fixture, with the exact Cauchy-Schwarz factor 1, 1.00036 and 1.00097). Its value did not change.
- Two CPU tests were added: the AdamW epsilon hypothesis of the first record (tested on the CPU alone) and the whole comparison scheme with a noisy gradient.

## Result per dtype

Counts from [raw.txt](raw.txt), case-sensitive, as the script counts them:

| Dtype | Measures | Cases | Failed measures | Failed cases |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 63 | 50 | 0 | 0 |
| BF16 | 63 | 45 | 0 | 0 |
| FP16 | 63 | 45 | 0 | 0 |

Worst value over the six update comparisons of each quantity (one update in whole, in two and in four chunks, the second step, the small weight scale and the step after a file reload), relative to the largest reference value, against the pinned relative bound:

| Quantity | BF16 worst | BF16 bound | FP16 worst | FP16 bound | FP32 worst (bound) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inference logits, score (FP32 graph) | 1.8e-7, 2.1e-8 | 1e-4 | 1.8e-7, 2.1e-8 | 1e-4 | 1.8e-7, 2.1e-8 (1e-4) |
| Loss | 7.8e-6 | 0.0125 | 9.7e-7 | 0.0015625 | 1.1e-7 (1e-4) |
| Loss of a single row (mask) | 3.6e-5 | 0.0125 | 2.8e-6 | 0.0015625 | 1.3e-7 (1e-4) |
| Gradient norm | 1.4e-4 | 0.0703125 | 2.7e-5 | 0.0087890625 | 1.1e-7 (1e-3) |
| Clip factor | 1.4e-4 | 0.0703125 | 2.7e-5 | 0.0087890625 | 8.3e-8 (1e-3) |
| Gradient | 1.9e-3 | 0.0703125 | 2.1e-4 | 0.0087890625 | 5.3e-7 (1e-3) |
| First moment | 1.8e-3 | 0.140625 | 2.0e-4 | 0.017578125 | 5.8e-7 (1e-3) |
| Second moment | 1.7e-3 | 0.28125 | 2.3e-4 | 0.03515625 | 6.3e-7 (2e-3) |
| Weights after the step, largest absolute difference | 0.00400 | 0.0050 (0.0042 at the small scale) | 0.00267 | 0.0042 (at the small scale) | 1.7e-5 relative (1e-3) |
| **Update against the device's gradient** | 7.4e-6 | 0.01 | 2.9e-5 | 0.01 | 2.1e-3 against its own gradient (0.01) |
| Next step loss of a replay against the CPU | 1.0e-6 | 0.0125 | 6.4e-7 | 0.0015625 | 5.2e-8 (1e-4) |
| Next loss after a reload from a file | 7.4e-6 | 0.0125 | 2.1e-7 | 0.0015625 | 3.1e-8 (1e-4) |
| Repeated row, changed padding ids | 0 | 1e-6 | 1.1e-7, 0 | 1e-6 | 1.1e-7, 0 (1e-6) |

The measures of the first record that passed agree with it (gradient 1.9e-3 and 2.1e-4, moments, loss). The weights of BF16 differ from the CPU's continuing reference by 0.0040 at most, the two-rate move of a weight whose step has the other sign, and pass on all 12 mixed lines. The update line is new in kind: it tests the optimizer given the gradient, so its error (1e-5 of the scale at most) is the FP32 error of the optimizer, and it says nothing about how close the update of the true gradient is (by the derivation it is not bounded for a near-zero gradient).

## What this shows and does not show

- Passed: every limit of the suite for the three dtypes, including the reduction over one, two and four chunks, the next step, the replay and the reload from a CPU file and back, and all five controls of each mixed update, among them the reference gradient of twice the size, which each format's gradient bound refused as derived.
- Not shown: that the limits are tight (the derived bounds for loss, norm, clip, gradient and moments are 30 to 10,000 times wider than the measured error, and are worst-case models, not estimates), that the mixed update of the CPU's own gradient is close (it is not, by the derivation), that the near-zero reading for the BF16 element 9599 of the first record is right (the CPU alone does not explain it), that a larger model, more than three steps, another seed or another device stays inside them, and any timing. One layer of width 32, one seed (the weights of `GPT.init(17)`) and one GPU.
- This run passing is not evidence that the second derivation is right in general. It was derived before the run and passed the first time. Limits were not adjusted after seeing it.
- The step counts of the weights bound (steps 1 to 3) mean the suite makes no claim for a fourth step or later: the exact factor grows to 1.165.

## How to repeat

Hold the `gpu` lock, run `pwsh -NoProfile -File verify/conformance.ps1 -Gpu` alone on the idle GPU from a clean checkout of the revision above. The script writes `raw.txt`, `results.json` and `per_dtype.json` into a new folder of `runs/` and fails on any failed line or a count other than 63 measures for each dtype, 50 FP32 cases and 45 cases for each of BF16 and FP16.
