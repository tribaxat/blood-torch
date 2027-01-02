# RMS norm and gated feed-forward for dense Qwen3

[`qwen3_layers.blood`](../qwen3_layers.blood) computes the normalization and feed-forward parts of the dense Qwen3 block pinned by the [Qwen3-4B descriptor](qwen3.md#conventions), forward and backward, in FP32 on the CPU ([#156](https://github.com/tribaxat/blood-torch/issues/156)). It is native Blood: no Python or PyTorch is used in it or in its tests.

It is a building block, like [grouped-query attention](grouped-attention.md). No model, trainer, worker or CUDA path calls it yet. The GPT path is unchanged: its layer norm, GELU and projections in `kernels.blood`, `layers.blood` and the tape are neither used nor changed.

## Use

```blood
let c = bloodtorch.Qwen3Config.qwen3_4b()
let n = bloodtorch.RmsNorm.hidden(c).forward(x,gain)?        // RmsForward, with n.y
let q = bloodtorch.RmsNorm.head(c).forward(q_proj,q_norm)?   // each head of head_dim values
let g = n.backward(dy)?                                      // RmsGrads: dx, dgain

let b = bloodtorch.Qwen3FeedForward.from_qwen3(c)
let f = b.forward(x,post_norm,gate,up,down)?                 // FeedForwardPass, with f.out
let d = f.backward(gate,up,down,dy)?                         // FeedForwardGrads
bloodtorch.qwen3_residual_add(mut x,attention_out)?           // x += attention_out
```

| Type | Fields | From a `Qwen3Config` |
| --- | --- | --- |
| `RmsNorm` | `width`, `epsilon` (float64) | `hidden(c)` for `input_layernorm`, `post_attention_layernorm` and `model.norm`. `head(c)` for `q_norm` and `k_norm` |
| `GatedMlp` | `hidden`, `intermediate` | `from_qwen3(c)`, 2,560 and 9,728 for Qwen3-4B |
| `Qwen3FeedForward` | `norm`, `mlp` | `from_qwen3(c)`: the hidden norm and the feed-forward |

All inputs are row-major FP32. Matrices are `[outputs, inputs]`, as the descriptor and safetensors store them: `gate_proj` and `up_proj` are `[intermediate, hidden]` and `down_proj` is `[hidden, intermediate]`.

## Conventions

- **Norm.** `y = x / sqrt(mean(x^2) + epsilon) * gain` over each row of `width` values. No mean is subtracted and there is no bias. Epsilon is kept in float64, as in the descriptor, and added inside the square root. The sum of squares and the scale are taken in float64 and each output is rounded to FP32 once.
- **Query and key norms.** `RmsNorm.head(c)` has the width `head_dim`. A projection of `[rows, heads * head_dim]` values is then `rows * heads` rows, one per head, and every head uses the same `q_norm` or `k_norm` gain. Apply it after the projection and before the rotary turn of [grouped-query attention](grouped-attention.md). Values get no norm.
- **Feed-forward.** `down(silu(gate(x)) * up(x))` with `silu(z) = z / (1 + exp(-z))` and no bias. The projections sum in FP32. SiLU, its derivative and the product with the up projection are taken in float64 and rounded once. `gated_silu` and `gated_silu_slope` expose them for one value.
- **Residual order.** A block is `x = x + attention(norm(x))`, then `x = x + mlp(norm(x))`. `Qwen3FeedForward` computes the second half: the residual adds to the stream as it was before the norm. `qwen3_residual_add` adds the attention half's output to the stream.
- **Gradients.** `RmsForward.backward` gives the input gradient and the gain gradient, summed over rows. `MlpForward.backward` gives the input gradient and those of the three matrices in their stored layout. `FeedForwardPass.backward` gives `dx`, which includes the residual, then `norm.dgain` and `mlp.dgate`, `mlp.dup` and `mlp.ddown`. `mlp.dx` is the gradient of the normalized stream.
- **Backward precision.** The norm's backward works in float64. The feed-forward's backward keeps the gradient of the product and those of the gate and up projections in float64, sums every gradient in float64 and rounds each result to FP32 once. The forward projections sum in FP32.
- **Memory.** A pass keeps its input, and the feed-forward keeps its gate and up projections and their product, `3 * rows * intermediate` values. The weights are not copied. Pass the same matrices to backward as to the forward. The feed-forward's backward holds float64 work arrays of `3 * rows * intermediate + 2 * rows * hidden` values.

## Zeros and extreme values

- A zero row normalizes to exact zeros, with a zero gain gradient and the input gradient `gain * dy / sqrt(epsilon)`. A zero input to the feed-forward gives zero output and exactly zero gradients for any finite output gradient, so the feed-forward block passes a zero row through and its input gradient equals the output gradient in value. This holds at widths 1 with `gate = up = 1`, `down = 2` and the output gradient `FP32_MAX`, where the gradient of the product, `2 * FP32_MAX`, would be infinite in FP32 and infinity times zero would be NaN. The residual is an IEEE addition, so a negative zero in the output gradient can come back as a positive zero.
- **Intermediates.** The norm's float64 intermediates stay finite for every finite FP32 input and accepted epsilon. The feed-forward's backward intermediates stay finite in float64 whenever its forward values are finite. Its forward projections sum in FP32 and can overflow for large inputs (see below), and the backward of such a pass can return infinities or NaN.
- **Rounding to FP32.** Each FP32 result is its float64 value rounded to nearest once. It becomes infinite only from `FP32_MAX` plus half an ulp, `2^128 - 2^103`, on. A real value just above `FP32_MAX` can therefore round to `FP32_MAX`: a zero row with unit gains, epsilon `1 - 2^-30` and the output gradient `FP32_MAX` has the real input gradient `FP32_MAX * (1 + 2^-31)`, and the result is `FP32_MAX`. The float64 value can differ from the real one by a few float64 ulps, so near that threshold the float64 value decides.
- In exact arithmetic every output of the norm is at most `sqrt(width) * |gain|` in size, for any accepted epsilon and any finite input. The squares cannot overflow because they are taken in float64, and a row of values at the FP32 limit normalizes to its gain. A gain near the FP32 limit can still give an infinite output: at width 2 with epsilon 1e-6, the row `[FP32_MAX, 0]` with the first gain `FP32_MAX` has the real first output `sqrt(2) * FP32_MAX`, and the result is positive infinity.
- In exact arithmetic the input gradient of the norm is at most `(1 + sqrt(width)) * max|gain * dy| / sqrt(epsilon)`. At the descriptor's epsilon of 1e-6 that is a factor of about 4,500 at width 12. A large output gradient or a tiny epsilon, which the descriptor allows, can take it past FP32: a zero row with unit gains and an output gradient of `FP32_MAX` has the real input gradient `1000 * FP32_MAX`, and the result is positive infinity.
- The input gradient of entry `j` is evaluated as `inv * ((a_j * Q_j - x_j * D_j) / (width * s) + a_j * epsilon / s)` with `a = gain * dy`, `s = mean(x^2) + epsilon`, `inv = 1 / sqrt(s)`, and `Q_j` and `D_j` the sums of `x^2` and `x * a` over the other entries. That is the usual `inv * (a - x * mean(x * a) / s)`, because the own term of entry `j` is zero, but a large entry's own square no longer absorbs the smaller ones. For the row `[2^40, 1]` with unit gains, epsilon 1e-6 and the output gradient `[2^120, 0]`, the first input gradient is `2^120 * (1/2 + epsilon) / s^1.5`, about 1.414216, where sums over the whole row give about `2.83e-6`. The float64 error of the bracket is a few ulps of the sum over the other entries `k` of `|x_k| * (|a_j * x_k| + |x_j * a_k|)`, so a value whose other entries cancel among themselves can still lose digits.
- The input gradient also keeps epsilon's share where `mean(x^2) + epsilon` rounds to `mean(x^2)` in float64. For the row `[2^20, 2^20]` with unit gains, epsilon 1e-6 and the output gradient `[2^75, 2^75]`, each input gradient is `2^15 * 1e-6 = 0.032768`, where the usual form `inv * (a - u * mean(u * a))` with `u = x * inv` returns zero.
- `gated_silu` and `gated_silu_slope` are finite for every finite input: at the FP32 limit SiLU returns the input with slope 1, and at its negative it returns zero with slope zero.
- The feed-forward itself does not bound its output. Projections of large inputs can go beyond FP32. In a block the norm comes first, so the feed-forward sees bounded values.

## Refusals

Each is a `Qwen3LayerError` with a `message()`, raised before anything is computed or written. The shape is checked first, then the rows, the gain and the matrices in that order. Backward first checks the saved pass, because its fields are public and a caller can build or change one, then the matrices, then the output gradient. `RmsForward.check`, `MlpForward.check` and `FeedForwardPass.check` run that first step on their own.

| Error | When |
| --- | --- |
| `Shape` | A width, hidden or intermediate size of zero or above 1,048,576, an epsilon that is not positive and finite, or a `Qwen3FeedForward` whose norm and feed-forward widths differ |
| `Rows { input, width, actual }` | An input that is empty or not a whole number of rows, such as a query projection that ends inside a head |
| `Length { input, expected, actual }` | The gain (1), `gate_proj` (2), `up_proj` (3), `down_proj` (4), the output gradient (5) or the residual added to a stream (6) with another number of values. `qwen3_residual_add` leaves the stream unchanged when it refuses |
| `Pass { part, expected, actual }` | A saved pass given to backward whose parts do not fit its shape and saved input: the gain (1), the row scales (2), the output (3), the gate projection (4), the up projection (5), their product (6), the feed-forward input of a block against its norm output (7) or the block output (8) |

`input` 0 is the input rows. A saved input that is not a whole positive number of rows is `Rows` with `input` 0, and a block pass whose norm or feed-forward differs from its own block is `Shape`. A transposed matrix has the same number of values as the right one and cannot be told apart by these checks.

## Check

[`qwen3_layers_tests.blood`](../qwen3_layers_tests.blood) runs with `build.ps1`. After the [session setup](stack.md#commands), run the build and the focused tests with fresh verdicts.

```powershell
$env:BLOOD_NO_VERDICT_CACHE = '1'
pwsh -NoProfile -File build.ps1
if ($LASTEXITCODE) { throw 'Build failed' }
.tools\bin\blood.exe test --list
if ($LASTEXITCODE) { throw 'Test discovery failed' }
.tools\bin\blood.exe test -k "block layers"
if ($LASTEXITCODE) { throw 'Focused block layer tests failed' }
```

The eight tests are named `block layers …`. Generated inputs use value `i` of input `s` as `((37i + 13 floor(i/7) + 101s + 5) mod 127 - 63) / 64` and gains as `1 + ((5i + 3s) mod 9 - 4) / 32`, both exact in FP32. The matrices are those of block 0 of the [tiny fixture, version 1](qwen3.md#tiny-fixture-version-1), whose BLAKE3 identity the composition test asserts and prints as `measure layers fixture`.

An output difference is divided by the larger of a floor and the absolute value of the reference. The floor is 1, except for the feed-forward at input scale `s`, where it is `max(1, s^2)`, so 16,777,216 at scale 4,096, and for gradients against a closed form, each of which is divided by the absolute value of its closed form. A directional difference is divided by 1 plus the sum of the absolute terms of the analytic derivative. Directional derivatives are the analytic gradients along a fixed direction, against central differences with a step of 1e-6 of the float64 reference. At extreme values each input moves in proportion to its size.

| Comparison | Bound, set before the first run |
| --- | --- |
| Norm over rows and over heads against a float64 reference and the descriptor's norm, rows near epsilon, and the final norm of the descriptor reference | 1e-5 |
| Norm on an ordinary row, zeros, subnormal values, values at the FP32 limit mixed with small ones and the limit alone: forward against float64, and directional derivatives of input and gain | 1e-5 and 1e-4 |
| Input gradient of the row `[2^20, 2^20]` with unit gains, epsilon 1e-6 and the output gradient `[2^75, 2^75]`, whose mean square absorbs epsilon in float64, against the closed form `gain * dy * epsilon / (mean(x^2) + epsilon)^1.5`, relative to it. The usual form gives zero there | 1e-5 |
| Both input gradients of the row `[2^40, 1]` with unit gains, epsilon 1e-6 and the output gradient `[2^120, 0]`, whose mean square absorbs the second entry, against their closed forms, each relative to itself. Sums over the whole row and the usual form each miss the first | 1e-5 |
| Positive infinity where the real value passes `FP32_MAX` by more than half an ulp: `[FP32_MAX, 0]` with the first gain `FP32_MAX`, and a zero row with the output gradient `FP32_MAX` at epsilon 1e-6. `FP32_MAX` itself for the same zero row at epsilon `1 - 2^-30`, whose real value is just above it. Half that gain and an output gradient of 1 against float64 | Equal, and 1e-5 |
| Feed-forward at widths 1 with the output gradient `FP32_MAX`, whose intermediate gradient passes FP32: exactly zero gradients at a zero input and `dx = dy` in the block, and at input 1 with `up = 1/4` the finite input, `gate_proj` and `down_proj` gradients against closed forms, each relative to itself, and an infinite `up_proj` gradient | Exact, 1e-5 and equal |
| SiLU slope against central differences. SiLU and its slope at 0, 1 and -1 against closed forms | 1e-5 and 1e-7 |
| Feed-forward at input scales 1, 0 and 4,096 against a float64 reference and the descriptor's projection and SiLU (the last scale measured against its square), and directional derivatives of the input, each matrix and all together | 1e-5 and 1e-4 |
| Feed-forward block on ordinary rows and on a zero row and an extreme row, and directional derivatives of the input, gain, each matrix and all together. At the three rows together and at the extreme row alone, with each input value moving in proportion to its size, the gradient through the norm and those of the gain and matrices are compared with the block without its residual, whose term `dy . v` would hide them, and `dx` is checked to be `dy` plus the gradient through the norm. These are part of the reported maximum | 1e-5 and 1e-4 |
| Both tiny blocks and the final norm, composed from these layers, the per-head norms, [grouped-query attention](grouped-attention.md) and `qwen3_residual_add`, against the descriptor reference | 1e-4 |
| A subtracted mean, epsilon after the square root, another epsilon, one norm over all heads, GELU, gate and up swapped, no SiLU, no up projection, a norm after the residual, a residual onto the normalized stream, no residual, and the derivatives of some of these | A value must move by more than 1e-3 |
| The composed blocks without the query and key norms | Block 0 must move by more than 1e-4 |
| Zero rows, rows far past the feed-forward output, a row on its own, refused residual adds, and `dx` as `dy` plus the gradient through the norm | Exact zeros or equal bits |
| Saved passes with one part cut by one value, another epsilon or intermediate size, a feed-forward pass of fewer rows than its norm pass, and their unchanged copies, including a width-2 pass whose input is cut to one value with one row scale and a one-value gradient | Refused with the named error, copies accepted |
| The input gradient of the zero row in the block against its output gradient, which starts with a negative zero | Equal in value |

The float64 references follow the conventions on this page and the descriptor, so they would share a wrong reading of the architecture. No comparison with PyTorch or with real Qwen3 weights has been made.

## Build record

| Commit | Command | Exit code | Recorded lines |
| --- | --- | --- | --- |
| 3219962 | `pwsh -NoProfile -File build.ps1` | 0 | `ok: built tensor_demo.main -> runs/tensor.exe` and the four tensor demo lines. No `measure layers` line |
| 3219962 | `pwsh -NoProfile -File coordinator:focused-tests.ps1` | 0 | `picked=8 executed=8 passed=8 failed=0 skipped=0 refused=0` and the `measure layers` lines below |
| 3219962 | `pwsh -NoProfile -File runtime/build.ps1` | 0 | `ok: check`, CPU worker built |
| 3219962 | `pwsh -NoProfile -File runtime/build.ps1 -Gpu` | 0 | `ok: check`, CUDA worker built, not run |
| 3219962 | `pwsh -NoProfile -File gpu/build.ps1` | 0 | `ok: check`, CUDA trainer built, not run |
| 3219962 | `pwsh -NoProfile -File vulkan/build.ps1 -CheckOnly` | 0 | `ok: check` |

`coordinator:focused-tests.ps1` is the maintainer's test runner, which is not in this repository. The `blood.exe test -k "block layers"` command above selects the same tests by name.

The runs at 3219962 are from before the review fixes: the norm's input gradient without each entry's own term, the feed-forward backward in float64, the checks of saved passes, and the cases added for them (the row `[2^40, 1]`, the epsilon `1 - 2^-30`, the feed-forward at widths 1 and the saved-pass refusals). These have no recorded result yet.

### Measured at 3219962

Full revision `32199621ea1b46cb2d26429457f07a071079016c`. The tiny fixture, version 1, has the BLAKE3 identity `27416e6a9179f52820e8bb68dd2e22ea86f03858137fab2c7e5b5b88fc84a1f7`.

| Largest relative difference | Measured | Bound |
| --- | --- | --- |
| Norm over rows against float64 and the descriptor's norm | 4.771218316259579e-8 | 1e-5 |
| Norm over heads | 4.173292337990573e-8 | 1e-5 |
| Norm on rows near epsilon | 2.8342234559275425e-8 | 1e-5 |
| Final norm of the descriptor reference | 7.138491731763798e-8 | 1e-5 |
| Norm on zeros, subnormal and extreme rows | 4.771218316259579e-8 | 1e-5 |
| Norm directional derivatives | 1.2832384416183625e-7 | 1e-4 |
| Norm input gradient whose epsilon the mean square absorbs | 2.5247572468697606e-9 | 1e-5 |
| SiLU slope against central differences (absolute) | 4.010780685348436e-8 | 1e-5 |
| Feed-forward forward | 1.391163095831871e-8 | 1e-5 |
| Feed-forward directional derivatives | 1.4520916891011158e-7 | 1e-4 |
| Feed-forward block forward, and on the zero and extreme rows | 7.711435867641114e-8 and 6.222598614158414e-8 | 1e-5 |
| Feed-forward block directional derivatives, and at the extreme rows | 1.996233147778499e-6 and 1.996233147778499e-6 | 1e-4 |
| Composed tiny blocks 0 and 1 against the descriptor reference | 1.0191902355405347e-7 and 1.659334360748499e-7 | 1e-4 |
| Final norm of the composed blocks | 3.895209142457112e-7 | 1e-4 |

All eight focused tests passed, with no failures, skips or refusals. The exact checks, the refusals and the counterexamples are assertions in those tests and print no number.
