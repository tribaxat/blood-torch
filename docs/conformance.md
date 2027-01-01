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

The bounds are about 1e3 to 1e4 times the FP32 rounding error that the operations of one such step can add (a few units of 6e-8 per stage, summed over a few thousand terms), and they were written into `Limits.pinned()` before the first comparison on hardware. They are deliberately not tight. The measured values are about four orders of magnitude inside them, so a regression has room to show before a bound is hit, but a different kernel that is wrong by more than one part in a thousand is refused for every quantity except the weights, whose bound is relative to the weights themselves: one step moves a weight by about 2e-3 and weight decay by 1e-4 of it, inside that bound. The update is therefore compared as its own measure, against its own scale, and a CPU update without decay or at half the rate must be refused (CPU test and device control). At the 0.25 weight scale the margin of the update bound is only about 5 (4.3e-6 against 2.0e-5), so a larger model or scale needs its own record. Tighten them only with a measured record. The bounds for BF16 and FP16 are [derived below](#limits-for-bf16-and-fp16); mixed precision itself lives in [precision](precision.md).

Clipping is covered on both sides: the pinned weights give a gradient norm of 2.77 and a clip factor of 0.36, and the same weights scaled by 0.25 give 0.56 and no clipping. Both are compared.

## Controls

Every comparison has a way to fail. The CPU tests check that a wrong vector, a length mismatch, a non-finite value and no data are refused, that another padding id changes nothing but another prompt id changes the gradient, that a repeated row weighs like the row alone and a row with another answer does not, that two chunks add up to the whole batch, and that an invalid mask is refused. On the device each update is also compared with a reference that leaves out row 3, with the weights of the step before, with an update without weight decay and with an update at half the rate. All four comparisons must be refused.

## Limits for BF16 and FP16

These limits are derived from the unit roundoff of the two formats and from the places in this code path where a value is rounded, and they are pinned in `Limits.for_dtype(dtype, layers, rate)` of [conformance.blood](../conformance.blood) before the first BF16 or FP16 comparison run. A bound is never changed after a run has been seen. If one is wrong, a new derivation goes into a new commit, every dtype is rerun after it, and the earlier record stays in the repository labelled superseded. `Limits.for_dtype("fp32", ..)` is `Limits.pinned()`. The modes are the two that the CUDA trainer already has (`Precision { bf16: true }` and `Precision { fp16: true, scale: 128 }`, see [precision](precision.md)); nothing is added to the public API.

**Where the rounding happens.** Only the four block projections round their operands: QKV, attention output and both feed-forward projections, in the forward pass, in the product for the activation gradient and in the product for the weight gradient ([Plan.project](../gpu/precision.blood), `cvt.rn` to BF16 or FP16 of both operands, then `mma.sync` with FP32 accumulation). That is 12 products per layer, the count the trainer checks after every step. Attention scores and values, layer norm, softmax, the classifier head, the loss, every reduction, the AdamW update and the stored weights and moments stay FP32. The decoder and the scorer build their graph without a precision, so they have no mixed product at all and keep the FP32 bounds.

**One product.** Rounding to nearest gives a relative error of at most u on each operand: u = 2^-8 = 0.00390625 for BF16 (8 significant bits) and u = 2^-11 = 0.00048828125 for FP16 (11 significant bits). A product a*b then carries a relative error of at most 2u, and a sum of them is off by at most 2u times the sum of the absolute terms, the FP32 accumulation adding far less (the existing FP32 bounds). Write eps = 2u: 2^-7 = 0.0078125 for BF16 and 2^-10 = 0.0009765625 for FP16. The bound is taken relative to the largest value of the compared vector, as for FP32, and errors of the products along one path add linearly (no cancellation between stages, and no amplification by cancellation inside a sum). That first-order worst-case sum is the model. A measured value above a bound that follows from it is a finding against the model, not a reason to change the bound.

**Products on a path** for a model of L blocks: 4L on a forward path (qkv, out, up, down of every block). A gradient element depends on the forward products that made its saved activations, on the backward products that carried the gradient to it, and on its own weight product: 4L + 4L + 1 = 8L + 1. The head is FP32, so the softmax gradient enters exact up to the forward error of the logits, which is second order (the logits are small near the pinned weights). For L = 1: e_fwd = 4 eps, e_grad = 9 eps.

| Quantity | Derivation | BF16 | FP16 |
| --- | --- | --- | --- |
| Inference logits, inference score, next id | FP32 graph: no mixed product | 1e-4, equal | 1e-4, equal |
| Loss (sum over valid targets) | The head is FP32: the error of a loss is at most `2 * max row norm of the head * norm of the last layer output * e_fwd` over the loss per target. The head weights have a norm of at most 0.17 per row (257 rows of 32 values of standard deviation 0.02, largest about 0.15), the final layer norm output has norm sqrt(32) = 5.66 and a loss is at least 5.5 (ln 257) per target, so the factor is 2 * 0.17 * 5.66 / 5.5 = 0.35, taken as 0.4: loss = 0.4 * e_fwd | 0.0125 | 0.0015625 |
| Gradient norm and clip factor | A relative error of the norm is at most that of the gradient: e_grad. The clip factor 1/(norm + 1e-6) inherits it | 0.0703125 | 0.0087890625 |
| Gradient (read from the moments with the device's own clip factor) | e_grad | 0.0703125 | 0.0087890625 |
| First moment after a step | (1 - 0.9) * clip * gradient added to a shared moment: the errors of gradient and clip, 2 e_grad | 0.140625 | 0.017578125 |
| Second moment after a step | 0.05 * (clip * gradient)^2: a square doubles the relative error of gradient and clip, 4 e_grad | 0.28125 | 0.03515625 |
| Loss of a replay and of the next step | As the loss: the operands of a replay are bit for bit those of the run it repeats, and a rounding flips only where an FP32 atomic-sum difference of about 1e-7 crosses a rounding boundary, which changes at most one stage by eps | 0.0125 | 0.0015625 |
| Weights after one step | A first step moves a weight by rate * sign(gradient) and the following steps by at most rate (below). A gradient whose sign a rounding error decides moves a weight by up to 2 * rate = 0.004, so this bound is `abs 0.004 + 1e-3` of the largest weight | 0.004 + 1e-3 | 0.004 + 1e-3 |
| Update (weights after minus before), first step | On elements where the sign of the first moment is the same on both sides, the step is rate * c*g/(c*abs(g) + 1e-8): equal on both sides. It keeps the FP32 bound of 1e-2 of the delta's scale | 1e-2 | 1e-2 |
| Update, any later step | d = (m/(1 - 0.9^n)) / (sqrt(v/(1 - 0.95^n)) + 1e-8) carries the relative error of the first moment plus half that of the second, 2 e_grad + 2 e_grad = 4 e_grad of the delta's scale | 0.28125 | 0.03515625 |
| Repeated row, changed padding ids | Identical operands round alike: the FP32 bound | 1e-6 | 1e-6 |
| Reduction over 1, 2 and 4 chunks | Each chunk rounds the same operands: the same bounds as one chunk | as above | as above |

**Why a comparison starts from the device state.** AdamW divides by a root of the second moment, so an element whose gradient is smaller than its rounding error takes a step of the wrong sign, and the weight is then 2 rate away, far more than eps. The gradient of the next step is evaluated at that different weight, and no bound in u covers the growth. For BF16 and FP16 the CPU reference of every step after the first therefore starts from the weights and moments that the device downloaded after the step before, and each step is compared as a single transition from one shared state. The same holds for a state loaded from a file. The FP32 run keeps its continuing reference. The bound `|d| <= 1` on a step (so that a flip moves a weight by at most 2 rate) follows from the Cauchy-Schwarz inequality on the bias-corrected moments for the first four steps with these betas (0.9 and 0.95) and is checked by a CPU test with adversarial gradient sequences (largest value seen: the rate).

**The update on elements the rounding did not decide.** For BF16 and FP16 the update is compared only where the sign of the first moment after the step is the same on the device and on the CPU, and the number of elements left out is printed (`info`). An element is left out only if a rounding error was larger than its gradient, which the gradient bound already limits to gradients below `rel * scale`. With FP32 nothing is left out. The no-decay and half-rate controls (below) run only where the derived bound is smaller than the effect the control has on the CPU reference, so that the control can be seen; where it cannot, the suite prints `info control .. not resolvable` and counts no case. Decay moves a weight by `rate * 0.05 * weight`, 5 percent of the delta scale at a weight of 1 (the layer norm gains) and 1.25 percent at the 0.25 weight scale.

**FP16 range.** An FP16 operand below 2^-14 = 6.1e-5 is subnormal with an absolute error of at most 2^-25 = 3.0e-8. With the loss scale of 128 the largest scaled operand is about 128, far below 65504. The weights are 0.02 in scale, so about 0.25 percent of them are in the subnormal range, with an absolute error that is 1e-6 of a typical weight: inside eps. A scale or range error shows up as a non-finite value, which the trainer refuses as a skipped update, and the suite counts it as a failure.

**Counterexamples for the new dtypes.** Besides every control of the FP32 suite, which runs against the dtype's own bounds (a reference without row 3, the weights of the step before, an update without weight decay and at half the rate), each BF16 and FP16 update is also compared with the FP32 bounds of its weights and of its gradient, and both comparisons must be refused: a sign flip moves one weight by 0.004 against 0.001, and the gradient error is larger than 1e-3. For BF16 the gradient is also compared with the FP16 bound, and must be refused. CPU tests check that the derived bounds are the formulas above, that a value inside the BF16 bound is refused by the FP16 and FP32 bounds, that a sign flip moves a weight by 2 rate and is the only element a sign test leaves out, and that one step never moves a weight by more than the rate.

## Hardware record for BF16 and FP16

The first complete run of all three dtypes on one RTX 3090 is in [benchmarks/conformance-55](../benchmarks/conformance-55/README.md) (revision `e7abb9f`, limits pinned in `061e275`, with `raw.txt`, `results.json` and hashes). FP32 passes 63 measures and 50 cases. **BF16 and FP16 fail**, and the limits were not changed after the run:

- Loss, gradient norm, clip factor, gradient, both moments, weights, the replay and the next step after a reload are inside the derived limits for both dtypes, by a factor of 30 to 10,000 (gradient error 1.9e-3 for BF16 against 0.0703, 2.1e-4 for FP16 against 0.0088). Inference is the FP32 graph and matches the FP32 bounds unchanged.
- The update of the weights fails on 5 of 6 BF16 lines and 4 of 6 FP16 lines. The assumption that an element whose sign agrees takes the same step on both sides does not hold (worst difference 65 percent of the delta's scale for BF16, 17 percent for FP16, with no sign difference at all for FP16 on the first step). The cause is not established. The likely one, that the AdamW epsilon of 1e-8 turns the rounding noise of an almost-zero gradient into a full step, is a hypothesis.
- 20 counterexamples did not refuse: the worst-case bounds are 10 to 100 times wider than the measured error, so the FP16 bound does not refuse a BF16 gradient, the FP32 gradient bound does not refuse an FP16 gradient, and the FP32 weights bound refuses a mixed update only where a sign moved a weight by twice the rate. The counterexamples against a wrong reference all refused.

A second derivation (an update comparison above the first-moment bound, and controls that a worst-case bound can separate) needs the owner's decision and is not part of this change.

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
pwsh -NoProfile -File verify/conformance.ps1          # the 16 CPU harness tests; each must run and pass
pwsh -NoProfile -File verify/conformance.ps1 -Gpu     # also the FP32 part (63 measures, 50 cases) and BF16 and FP16 (63 measures each, 55 and 51 cases) on the local GPU, alone
```

The CPU tests are in [conformance_tests.blood](../conformance_tests.blood) and run in CI through `build.ps1`. The CUDA fixture is [verify/conformance-cuda.blood.txt](../verify/conformance-cuda.blood.txt). With `-Gpu` the script stages the library, builds the fixture, runs it (inference, masks and repeats and training for each of FP32, BF16 and FP16; a line of BF16 or FP16 has its dtype after `measure` or `case`) and writes `raw.txt` and `results.json` (revision, a dirty flag, GPU, driver, compiler, program and harness hashes) into a new folder in `runs/`. Hold the `gpu` lock. The script prints every failed line and fails on a changed count of measures or cases. It measures no time.

## Limits

- The fixture is one tiny model on one device index. The bounds are not a proof for large models: the error of a reduction grows with its length. [Large workspace](large-workspace.md) and [accumulation](accumulation.md) report those.
- The FP32 bounds of the table above are FP32 limits. BF16 and FP16 have their own, [derived above](#limits-for-bf16-and-fp16), and mixed precision itself is in [precision](precision.md). Recompute is not compared here. The CUDA worker, its JSON protocol and the workers' `save` and `restore` are covered by [snapshots](snapshots.md) and the other checks in the [verification guide](../verify/AGENTS.md), not by this suite.
- A candidate that is not CUDA needs a fixture like `conformance-cuda.blood.txt` for its own trainer. The harness and the reference are shared. The Vulkan backend has not been run against it.
- The paired fixtures, the real image model and the run on a real device belong to [#122](https://github.com/tribaxat/blood-torch/issues/122). Nothing here reads pixels.
