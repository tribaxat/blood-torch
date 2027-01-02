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
- **Memory.** A pass keeps its input, and the feed-forward keeps its gate and up projections and their product, `3 * rows * intermediate` values. The weights are not copied. Pass the same matrices to backward as to the forward.

## Zeros and extreme values

- A zero row normalizes to exact zeros, with a zero gain gradient and the input gradient `gain * dy / sqrt(epsilon)`. A zero input to the feed-forward gives zero output and exactly zero gradients, so the feed-forward block passes a zero row through and its input gradient is the output gradient, bit for bit.
- Every output of the norm is at most `sqrt(width) * |gain|` in size, for any accepted epsilon and any finite input. A row of values at the FP32 limit normalizes to its gain, and the squares cannot overflow because they are taken in float64.
- The input gradient of the norm is at most `(1 + sqrt(width)) * max|gain * dy| / sqrt(epsilon)`. At the descriptor's epsilon of 1e-6 that is a factor of about 4,500 at width 12. A tiny epsilon, which the descriptor allows, can make the gradient of a row near zero larger than FP32 holds, and it then becomes infinite.
- `gated_silu` and `gated_silu_slope` are finite for every finite input: at the FP32 limit SiLU returns the input with slope 1, and at its negative it returns zero with slope zero.
- The feed-forward itself does not bound its output. Projections of large inputs can go beyond FP32. In a block the norm comes first, so the feed-forward sees bounded values.

## Refusals

Each is a `Qwen3LayerError` with a `message()`, raised before anything is computed or written. The shape is checked first, then the rows, the gain and the matrices in that order. Backward checks the matrices, then the output gradient.

| Error | When |
| --- | --- |
| `Shape` | A width, hidden or intermediate size of zero or above 1,048,576, an epsilon that is not positive and finite, or a `Qwen3FeedForward` whose norm and feed-forward widths differ |
| `Rows { input, width, actual }` | An input that is empty or not a whole number of rows, such as a query projection that ends inside a head |
| `Length { input, expected, actual }` | The gain (1), `gate_proj` (2), `up_proj` (3), `down_proj` (4), the output gradient (5) or the residual added to a stream (6) with another number of values. `qwen3_residual_add` leaves the stream unchanged when it refuses |

`input` 0 is the input rows. A transposed matrix has the same number of values as the right one and cannot be told apart by these checks.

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

The seven tests are named `block layers …`. Generated inputs use value `i` of input `s` as `((37i + 13 floor(i/7) + 101s + 5) mod 127 - 63) / 64` and gains as `1 + ((5i + 3s) mod 9 - 4) / 32`, both exact in FP32. The matrices are those of block 0 of the [tiny fixture, version 1](qwen3.md#tiny-fixture-version-1), whose BLAKE3 identity the composition test asserts and prints as `measure layers fixture`.

An output difference is divided by the larger of 1 and the reference value. A directional difference is divided by 1 plus the sum of the absolute terms of the analytic derivative. Directional derivatives are the analytic gradients along a fixed direction, against central differences with a step of 1e-6 of the float64 reference. At extreme values each input moves in proportion to its size.

| Comparison | Bound, set before the first run |
| --- | --- |
| Norm over rows and over heads against a float64 reference and the descriptor's norm, rows near epsilon, and the final norm of the descriptor reference | 1e-5 |
| Norm on an ordinary row, zeros, subnormal values, values at the FP32 limit mixed with small ones and the limit alone: forward against float64, and directional derivatives of input and gain | 1e-5 and 1e-4 |
| SiLU slope against central differences. SiLU and its slope at 0, 1 and -1 against closed forms | 1e-5 and 1e-7 |
| Feed-forward at input scales 1, 0 and 4,096 against a float64 reference and the descriptor's projection and SiLU (the last scale measured against its square), and directional derivatives of the input, each matrix and all together | 1e-5 and 1e-4 |
| Feed-forward block on ordinary rows and on a zero row and an extreme row, and directional derivatives of the input, gain, each matrix and all together | 1e-5 and 1e-4 |
| Both tiny blocks and the final norm, composed from these layers, the per-head norms, [grouped-query attention](grouped-attention.md) and `qwen3_residual_add`, against the descriptor reference | 1e-4 |
| A subtracted mean, epsilon after the square root, another epsilon, one norm over all heads, GELU, gate and up swapped, no SiLU, no up projection, a norm after the residual, a residual onto the normalized stream, no residual, and the derivatives of some of these | A value must move by more than 1e-3 |
| The composed blocks without the query and key norms | Block 0 must move by more than 1e-4 |
| Zero rows, rows far past the feed-forward output, a row on its own, refused residual adds | Exact zeros or equal bits |

The float64 references follow the conventions on this page and the descriptor, so they would share a wrong reading of the architecture. No comparison with PyTorch or with real Qwen3 weights has been made.
