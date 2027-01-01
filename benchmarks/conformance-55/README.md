# Conformance suite on an RTX 3090 for FP32, BF16 and FP16 (#55)

> **Superseded by [conformance-55-second](../conformance-55-second/README.md).** The update limit of this record was derived wrongly (see Failures), and the second derivation in [docs/conformance.md](../../docs/conformance.md#second-derivation-the-update) replaced it, with a full rerun of all three dtypes in a new commit. Everything below is the record of the first run as it was, and stays as evidence.

One run of `verify/conformance.ps1 -Gpu` on one GeForce RTX 3090. FP32 passes all 63 measures and 50 cases, as in the earlier FP32 record. **BF16 and FP16 do not pass:** the limits derived before the run ([commit 061e275](https://github.com/tribaxat/blood-torch/commit/061e275e261e3056f87f768bd10d41a322f18fa1), text in [conformance.md](../../docs/conformance.md#limits-for-bf16-and-fp16)) held for every quantity except the update of the weights, and some of the counterexamples did not refuse. They are recorded as failures and no limit was changed after the run. The failures say the derivation is wrong or too loose in two places (below), and a second derivation needs the owner's decision.

## Run

| Item | Value |
| --- | --- |
| Revision | `e7abb9fbbd3b867424952ccd73483bd1144d89c6`, clean checkout (`dirty: false` in [results.json](results.json)) |
| Limits | `Limits.for_dtype` of [061e275](https://github.com/tribaxat/blood-torch/commit/061e275e261e3056f87f768bd10d41a322f18fa1), unchanged in the later commits |
| GPU and driver | NVIDIA GeForce RTX 3090, 24576 MiB, compute capability 8.6, driver 621.14, device index 0, nothing else using it (the `gpu` lock was held) |
| Host | AMD Ryzen 7 5700X, Windows 11 Pro, CUDA 13 toolkit of `.tools/cu13`, blood 0.0.25 |
| Program | `verify/conformance-cuda.blood.txt`, SHA-256 `2BFCD19564955F5CA0C8E44741BC5489BCE61784B4DBD4A4DB0AB0E548B79CCB` |
| Harness | `conformance.blood`, SHA-256 `621C55EE4E5D2D90C7A8BB176394DF90659122928838C791E0EA28C12C01ACE6` |
| Exit code | 1 (the script stopped on the failed lines, after writing the files) |
| Measured time | none |

```powershell
pwsh -NoProfile -File verify/conformance.ps1          # 16 CPU tests: executed=16 passed=16 failed=0
pwsh -NoProfile -File verify/conformance.ps1 -Gpu     # alone, gpu lock held: the run in this folder
```

Files: [raw.txt](raw.txt) is the output of the program, one `measure`, `case` or `info` line each, and [results.json](results.json) is written by the script. SHA-256: `raw.txt` `cb7d2511d0377995ff9ad9f28e39ad1565ed1af0a5f9f57c5b3178e0fbd96cb0`, `results.json` `7ddf92ced2146fbb4e8302ad9afd8128a104f7205e7384f0cb71302d1fade077`. Neither holds a local path or a user name. The script's own per-dtype counts in this run were written by a version that matched `FP16` and `fp16` without regard to case, so it counted one FP32 refusal case (`FP16 together with BF16 is refused`) under FP16 (`per_dtype.json`, not kept). The counts below come from `raw.txt` with a case-sensitive match, as the script does now.

## Result per dtype

A line begins with `measure` or `case` and, for BF16 and FP16, the dtype. Counts from [raw.txt](raw.txt):

| Dtype | Measures | Cases | Failed measures | Failed cases |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 63 | 50 | 0 | 0 |
| BF16 | 63 | 55 | 5 | 9 |
| FP16 | 63 | 51 | 4 | 11 |

Worst value over the six update comparisons of each quantity (one update in whole, split in two and split in four chunks, the second step, the small weight scale and the step after a file reload), relative to the largest reference value, against the pinned relative bound. The weights bound also has an absolute part of 0.004.

| Quantity | BF16 worst | BF16 bound | FP16 worst | FP16 bound | FP32 worst (bound) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inference logits (FP32 graph) | 1.8e-7 | 1e-4 | 1.8e-7 | 1e-4 | 1.8e-7 (1e-4) |
| Inference score (FP32 graph) | 2.1e-8 | 1e-4 | 2.1e-8 | 1e-4 | 2.1e-8 (1e-4) |
| Loss | 7.8e-6 | 0.0125 | 1.0e-6 | 0.0015625 | 8.0e-8 (1e-4) |
| Loss of a single row (mask) | 3.6e-5 | 0.0125 | 2.8e-6 | 0.0015625 | 1.3e-7 (1e-4) |
| Gradient norm | 1.4e-4 | 0.0703125 | 2.7e-5 | 0.0087890625 | 2.1e-7 (1e-3) |
| Clip factor | 1.4e-4 | 0.0703125 | 2.7e-5 | 0.0087890625 | 1.7e-7 (1e-3) |
| Gradient | 1.9e-3 | 0.0703125 | 2.1e-4 | 0.0087890625 | 5.0e-7 (1e-3) |
| First moment | 1.8e-3 | 0.140625 | 2.0e-4 | 0.017578125 | 6.7e-7 (1e-3) |
| Second moment | 1.7e-3 | 0.28125 | 2.3e-4 | 0.03515625 | 7.5e-7 (2e-3) |
| Weights after the step (largest absolute difference) | 0.0040 | 0.0050 (0.004 + 1e-3 of the largest weight) | 0.0027 | 0.0043 (at the small scale) | 1.7e-5 relative (1e-3) |
| Next step loss of a replay against the CPU | 9.3e-7 | 0.0125 | 5.4e-7 | 0.0015625 | 4.6e-8 (1e-4) |
| Next loss after a reload from a file | 7.3e-6 | 0.0125 | 1.2e-7 | 0.0015625 | 2.8e-8 (1e-4) |
| Repeated row, changed padding ids | 0 | 1e-6 | 0 | 1e-6 | 1.1e-7 (1e-6) |
| **Update** (later steps / first steps) | **0.41 of 0.28 on step 2; 0.65 of 0.01 on step 1** | see the update lines | **0.17 of 0.01 on step 1 (0.38 of 0.01 at the small scale)** | see the update lines | 2.1e-3 (1e-2) |

So the derived bounds are 30 to 10,000 times wider than the measured error for loss, norm, clip, gradient and moments. The gradient error is 1.9e-3 for BF16 and 2.1e-4 for FP16, 9 times apart against the 8 of the unit roundoffs. The weights differ by at most 0.0040 for BF16, which is the two-rate move (0.004) of a weight whose step has the other sign, and the bound 0.0050 holds on all 12 mixed lines.

## Failures

**The update of the weights fails where it is compared (9 of 12 lines).** The pinned limit for the first step is the FP32 limit of 1e-2 of the delta's scale, derived on the assumption that on an element whose sign is the same on both sides the step is `rate * sign` on both. It is not: a line shows a worst difference of 65 percent of the scale for BF16 (element 9599, a weight of the QKV projection) and 17 percent for FP16 (element 9189) on the first step, with FP16 having no sign difference at all on the first step (`sign of the first moment differs on 0`). The later steps fail for BF16 (0.41 against 0.28) and pass for FP16 (0.018 against 0.035) and for the step after a reload. The hypothesis, not tested, is that the gradient of such an element is analytically close to zero, so the CPU's tiny value divided by `|g| + 1e-8` gives a step near zero and the device's rounding noise (about 1e-7) gives a step of the full rate. The first derivation did not cover the constant `1e-8` of AdamW and did not ask for a minimum size of the gradient. The lines: [BF16 update](raw.txt) `measure bf16 step1 whole update`, `step2`, `step1 split 2`, `step1 split 4`, `small weights`, and FP16 `step1 whole`, `split 2`, `split 4`, `small weights`.

**Counterexamples that did not refuse (20 cases).** These are the failed `control` lines of [raw.txt](raw.txt). Each compares a BF16 or FP16 run with a bound that should be too tight for it. The FP16 bound (0.0088) did not refuse the BF16 gradient in 6 comparisons (the BF16 error is 1.5e-3 to 1.9e-3 of the scale, below it). The FP32 gradient bound (1e-3) did not refuse the FP16 gradient in 6 comparisons (errors 1.2e-5 to 2.1e-4) or the BF16 gradient at the small weight scale (1.0e-4). The FP32 weights bound (1e-3 of the largest weight) did not refuse the mixed update in 2 BF16 comparisons (second step and the step after a reload, where the weights differ by at most 1e-3) and 5 FP16 comparisons, where the largest difference is 3.5e-4 to 2.7e-3. The first derivation took these as certain, and the run shows that a worst-case bound that is 10 to 100 times wider than the measured error cannot separate two formats, and that a sign flip is not a property of every step. The counterexamples that compare a mixed run with a wrong reference all refused: a reference without row 3, a zero update for the weights of the step before, an update at half the rate, and an update without weight decay where the bound could see it (the control is not run where it cannot, see the `info` lines: BF16 second step and step after the reload). In the FP32 part all controls refused as before.

## What this shows and does not show

- Passed: for BF16 and FP16 every quantity except the update is inside the limit derived before the run, often by two orders of magnitude, including the reduction over one, two and four chunks, the next step, the replay and the reload from a CPU file and back. The decoder and the scorer are FP32 graphs and match the FP32 bounds unchanged. The products counted by the trainer were 12 per step on every update.
- Not shown: that the limits are tight, that the update of a first step is stable under mixed products, that a larger model or another device stays inside them, and any timing. One layer of width 32, one seed, the weights of `GPT.init(17)` and one GPU.
- **The earlier runs.** Three runs at the fixture's first versions saw BF16 or FP16 results before this one. Two produced no `results.json` (13:18 and 13:19, the fixture did not build). The third, a dirty-tree run of revision `18ffbf4` at 13:19:32 with two uncommitted compile fixes, stopped after the BF16 part with an `IoError` (the file `cpu_state.btr` of the first dtype already existed) and is kept as [dirty-run-raw.txt](dirty-run-raw.txt), SHA-256 `290ea66656a57ac792cf223d659e566ec35b44071f33e206e162f7b3ef8f8dab` (218 lines, program SHA-256 `322FF24BEE6F4A4F471E34C2B6099524801BDD31F3A5840913A450FB9AF46CD8`, harness as here; the diff to `e7abb9f` is only the naming of the state files by dtype and the compile fixes, no comparison or limit). Its 5 failed BF16 measures are the same 5 as here and its 7 failed BF16 cases are the first 7 of the 9 here (it stopped before the file step). The mask losses differ at the 1e-3 absolute level between the two runs, which is the FP32 atomic-sum nondeterminism of the device.
- **The last line of `raw.txt`.** `blood failure: std.Malformed` is not a measure. The fixture returns `std.Malformed` when any line failed (the end of `main`), after printing `summary measures=189 cases=156 failed=29`, and the runtime writes it to the output. It is the exit code 1 in the table above. `raw.txt` keeps the CRLF line ends of the Windows console.

## Decision for the owner

A second derivation is needed and is not part of this record: the update compared only above the size of the first-moment bound, and controls that a worst-case bound can separate. Changing a comparison or removing a control after this run is the change the guide forbids without a new derivation in a new commit and a rerun, so it was not done here. The first derivation and this run stay as they are.
