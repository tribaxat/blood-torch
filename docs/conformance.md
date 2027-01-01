# Backend conformance suite

New in the next release ([#55](https://github.com/tribaxat/blood-torch/issues/55)). A hardware candidate has to show the same training and inference semantics as the CPU before it is trusted with a run. This page says what is compared, with which pinned bounds, how the CPU part runs in CI and how the CUDA part runs on a GPU. It builds on the [backend contract](backend.md). Nothing existing changes: the harness is the root module [conformance.blood](../conformance.blood), used only by its tests and by the fixture, and no worker, trainer or public entry point calls it.

```blood
let c = bloodtorch.conformance_case(0)?                      // four rows of 128 positions, pinned
let p = c.g.init(17)
let want = bloodtorch.reference_gradient(c,p,c.mask)?        // CPU loss sum, mean gradient, norm and clip
let m = bloodtorch.measure("loss",[got_loss],[want.loss],bloodtorch.Limits.pinned().loss)
std.sys.Stdio.write_out("${m.line()}\n")?                    // measure loss n=1 worst_abs=.. bound=.. pass
```

## The fixture

Everything is pinned before any comparison: a one-layer model of width 32 (20,992 parameters, vocabulary 257), weights from `GPT.init(17)`, four rows of 128 positions, token ids from a fixed formula (1 to 250, with 0 as padding), an AdamW rate of 0.002 and decay 0.05, FP32 storage and FP32 compute. `conformance_case(salt)` returns the same rows for the same salt, and another salt gives another batch for a next step.

| Row | Content | What it exercises |
| --- | --- | --- |
| 0 | Prompt A (40 ids), answer X (6 ids), 45 real positions, 83 of padding | Answer mask: only the 6 answer targets score. Padding after the last position |
| 1 | The same ids as row 0 | A repeated input. It must score and weigh like row 0 |
| 2 | Prompt A again with answer Y | One prompt with a different target. It must not be confused with a repeat |
| 3 | Prompt B (119 ids), answer Z (10 ids), all 128 positions | A full row with no padding |

The mask has 28 valid targets. `answer_mask_error(mask, lengths, context)` refuses a mask of the wrong size, a value other than 0 or 1, a target inside padding, a row longer than the context and a mask with no target, each with its own message. The fixture knows nothing about pixels: a later image and text trainer supplies its own ids, lengths and answer mask to the same `Case`, and [#122](https://github.com/tribaxat/blood-torch/issues/122) adds the paired fixtures and the real-device run. A token row of a paired example is a row here, its answer bytes are the mask, and its padding is the tail.

## What is compared

`measure(name, got, want, tolerance)` compares two vectors and returns the largest absolute difference, the largest absolute reference value, the index of the worst element, the bound and the verdict. A value passes when the difference is at most `abs + rel * scale`, with scale the largest absolute reference value. A length mismatch, a non-finite value or no data fails whatever the bound. Each quantity is its own line, so one loose bound cannot hide a tight one.

| Quantity | How the device value is read | Pinned bound (`rel`) | Worst seen on an RTX 3090 (relative to scale) |
| --- | --- | --- | --- |
| Inference logits of the last answer position, rows 0 to 2 | Cached decoder logits against `GPT.forward` | 1e-4 | 1.8e-7 |
| Inference score of 45 positions | `Scorer.nats` against the masked loss sum | 1e-4 | 2.1e-8 |
| Next id | The decoder's argmax against the CPU argmax | equal | equal |
| Loss of one update (sum over valid targets, nats) | `micro` result | 1e-4 | 1.3e-7 |
| Gradient norm before clipping, and the clip factor | `micro` result, and `min(1, 1/(norm + 1e-6))` | 1e-3 | 8.6e-8 |
| Gradient | `(first moment after - 0.9 * first moment before) / (0.1 * clip)`, both moments downloaded | 1e-3 | 5e-7 |
| First and second AdamW moments | `GpuTrainer.download` | 1e-3 and 2e-3 | 4.2e-7 and 8.2e-7 |
| Weights after the update | `GpuTrainer.download` | 1e-3 | 1.0e-6 (1.7e-5 at the small scale) |
| The update itself (weights after minus weights before) | `GpuTrainer.download` before and after, against the CPU delta | 1e-2 of the delta's own scale | 4.8e-4 (3.4e-5 on the second step, 2.1e-3 at the small scale) |
| Reduction of the gradient | The same update sent as one chunk, as two chunks of two rows and as four chunks of one row, against one CPU reduction | as above | as above |
| Repeated row and changed padding ids | Loss of row 0 alone, of row 1 alone, and with other ids in the padding | 1e-6 | 1.1e-7 and 0 |
| Next step on the device | A second batch after the first update, with the CPU continuing from its own state | as above | as above |
| Replay | A new trainer from the downloaded state takes the second step | 1e-4 (loss) | 9.8e-8 |

The bounds are about 1e3 to 1e4 times the FP32 rounding error that the operations of one such step can add (a few units of 6e-8 per stage, summed over a few thousand terms), and they were written into `Limits.pinned()` before the first comparison on hardware. They are deliberately not tight. The measured values are about four orders of magnitude inside them, so a regression has room to show before a bound is hit, but a different kernel that is wrong by more than one part in a thousand is refused for every quantity except the weights, whose bound is relative to the weights themselves: one step moves a weight by about 2e-3 and weight decay by 1e-4 of it, inside that bound. The update is therefore compared as its own measure, against its own scale, and a CPU update without decay or at half the rate must be refused (CPU test and device control). At the 0.25 weight scale the margin of the update bound is only about 5 (4.3e-6 against 2.0e-5), so a larger model or scale needs its own record. Tighten them only with a measured record. Mixed precision has other bounds and lives in [precision](precision.md).

Clipping is covered on both sides: the pinned weights give a gradient norm of 2.77 and a clip factor of 0.36, and the same weights scaled by 0.25 give 0.56 and no clipping. Both are compared.

## Controls

Every comparison has a way to fail. The CPU tests check that a wrong vector, a length mismatch, a non-finite value and no data are refused, that another padding id changes nothing but another prompt id changes the gradient, that a repeated row weighs like the row alone and a row with another answer does not, that two chunks add up to the whole batch, and that an invalid mask is refused. On the device each update is also compared with a reference that leaves out row 3, with the weights of the step before, with an update without weight decay and with an update at half the rate. All four comparisons must be refused.

## Transfers, views and cleanup

`CudaBackend.upload` of a transposed, a sliced and a broadcast view downloads to the same values as the CPU materialization of that view, and a later change of the source is not seen on the device. After all tensors are released `live()` is 0. A trainer with a decoder and a scorer is opened and closed four times, and the free device memory after the fourth cycle may not fall by more than 8 MiB compared with the first (it fell by 0 bytes). That bound is a leak detector for one machine and is sensitive to other GPU users: run it alone.

## Save and reload across backends

The CPU state after a step is written as a resumable `BTR` file, read back, and the device takes the next step from it and matches the CPU. The device state after that step is downloaded, written, read by the CPU, and the CPU's next step matches the device. The weights and first moment survive the file bit for bit. A file that exists is not replaced, and a weights-only file or a truncated file is refused as a resume state (CPU test).

## Unsupported combinations

| Combination | Result | Where it is checked |
| --- | --- | --- |
| Mask value other than 0 or 1, or no valid target | `std.Malformed` on CPU and device, the state unchanged | CPU test, fixture |
| Token id outside the vocabulary | `std.Malformed` on CPU and device | CPU test, fixture |
| Trainer with no rows, a wrong weight count, FP16 together with BF16 | `std.Malformed` | fixture |
| Cached decoder or device scorer on a model with auxiliary memory | `std.Malformed` | fixture |
| BF16 or FP16 storage on the CPU adapter | `Tensor { UnsupportedDType }` | [backend contract](backend.md#refusals) |
| Sub, Div, Mean and Max on the CUDA adapter | `Unsupported` | [backend contract](backend.md#refusals) |
| `recompute` and mixed precision on the CPU worker | Refused at open | [recompute](memory.md#recompute), `recompute.ps1`, `precision.ps1` |

Recompute, mixed precision, the accumulation worker and the streamed trainers have their own CUDA checks and are not repeated here.

## Check

```powershell
pwsh -NoProfile -File verify/conformance.ps1          # the 12 CPU harness tests; each must run and pass
pwsh -NoProfile -File verify/conformance.ps1 -Gpu     # also 63 measures and 50 cases on the local GPU, alone
```

The CPU tests are in [conformance_tests.blood](../conformance_tests.blood) and run in CI through `build.ps1`. The CUDA fixture is [verify/conformance-cuda.blood.txt](../verify/conformance-cuda.blood.txt). With `-Gpu` the script stages the library, builds the fixture, runs it and writes `raw.txt` and `results.json` (revision, a dirty flag, GPU, driver, compiler, program and harness hashes) into a new folder in `runs/`. Hold the `gpu` lock. The script prints every failed line and fails on a changed count of measures or cases. It measures no time.

## Limits

- The fixture is one tiny model on one device index. The bounds are not a proof for large models: the error of a reduction grows with its length. [Large workspace](large-workspace.md) and [accumulation](accumulation.md) report those.
- Only FP32 is compared: the dtype-specific limits here are FP32 limits, and mixed precision is in [precision](precision.md). The CUDA worker, its JSON protocol and the workers' `save` and `restore` are covered by [snapshots](snapshots.md) and the other checks in the [verification guide](../verify/AGENTS.md), not by this suite.
- A candidate that is not CUDA needs a fixture like `conformance-cuda.blood.txt` for its own trainer. The harness and the reference are shared. The Vulkan backend has not been run against it.
- The paired fixtures, the real image model and the run on a real device belong to [#122](https://github.com/tribaxat/blood-torch/issues/122). Nothing here reads pixels.
