# A frozen GPT-2 on the tape

[`gpt2_tape.blood`](../gpt2_tape.blood) runs a GPT-2-shaped model on the [tape](autograd.md) with every backbone value frozen, so that an adapter can train over it on the CPU. It is a library API, and the [LoRA adapters](lora.md) of #41 are built on it. The worker, the presets and every file format are unchanged: the worker still refuses `step`, `fit` and `save` on a frozen BTP1 model, and no CUDA or Vulkan path exists for it.

The shape is the GPT-2 one: learned absolute positions, heads 64 channels wide, the tanh GELU, epsilon 1e-5, a tied embedding and no head bias. Anything else is `Gpt2TapeError.Config`, with the reason from `Gpt2Tape.config_error`: no auxiliary memory, `absolute_head` 64, epsilon 1e-5, 1 to 128 layers, a width of 64 to 4096 in steps of 64, a vocabulary of 257 to 65536 and at most 130000000 parameters (the limits of the BTP1 reader). GPT-2 small (12 layers, 768 channels, 50257 tokens, 123,751,680 parameters) fits. Rotary models stay with [`GptTape`](composable-gpt.md).

```blood
let g = bloodtorch.GPT { layers: 2, width: 128, vocab: 300, absolute_head: 64 }
let flat = bloodtorch.Gpt2Tape.init_flat(g,7)            // or the weights of a BTP1 model
let m = bloodtorch.Gpt2Tape.new(g,flat)?                 // contexts up to 128
let ps = bloodtorch.ParamSet.new()                       // the adapter entries, none of the model
let t = bloodtorch.GradTape.new(true)
let loss = m.loss(mut t,ps,ids,targets,time)?            // ids: rows*time tokens
bloodtorch.gpt2_backward(t,mut ps,loss)?
```

## What the model holds

`Gpt2Tape.new(g, flat)` takes the flat vector of the frozen CPU forward (`GPT.count` with `absolute_head` 64: the embedding table, the blocks, the final norm, then 128 position rows). `with_positions(g, flat, wpe)` replaces the 128 position rows by a table of 1 to 1024 rows, so that the context can be that long. The BTP1 file stores only 128 positions, so a longer context needs weights from another source; a longer table is never invented, and a context past the table is `TapeError.Tensor { Length }` at forward. Projection matrices are transposed on the way in, as in [`GptTape.new`](composable-gpt.md#parameter-names-and-the-flat-vector).

The model owns its tensors. A forward call puts a copy of each weight on the tape as a constant (`GradTape.input`), so a graph never changes the model, and **no model value has a gradient**: backward builds no buffer for it and runs no weight-gradient product. The copy holds about the size of the model for the life of the tape: 0.5 GB for GPT-2 small. `ParamSet` holds only what trains.

## The forward pass

| Step | Node |
| --- | --- |
| Embedding and positions | `embedding` of the token table and of the position table, added, reshaped to `[rows, time, width]` |
| Norms | `layer_norm` with epsilon 1e-5 (`LAYERS_NORM_EPS`) |
| Projections | `matmul` and `add` of the bias, weights `[inputs, outputs]` |
| Attention | One custom node: scores `q.k/8` of each 64-wide head, causal softmax, weighted values, no rotation. It keeps the lower triangle of the probabilities and reads q, k and v from its input. |
| GELU | One custom node, `0.5*z*(1+tanh(0.7978845608*(z+0.044715*z^3)))`, the expression of the frozen forward, with its slope kept |
| Head | `layer_norm`, then `matmul` with the transpose of the token table |

`Gpt2Tape.forward(m, mut t, ps, ids, time)` returns logits `[rows, time, vocab]`. A `time` of 0 or past the position table, or ids that do not fill whole rows, is `Length`; an id of `vocab` or more is `BadIndex`. A failed call leaves the tape as it was. `loss` adds the mean cross-entropy of `GptTape.loss`.

## The adapter

The model reads the set `ps` for the entries `h<i>.qkv.lora_a` `[width, rank]` and `h<i>.qkv.lora_b` `[rank, 3*width]` of layer `i`, and adds `(n1.a).b` to the qkv projection when both exist. One of the two alone is `TapeError.UnknownParam`, and so is any entry of the set that is not such a matrix of a layer of the model (a mistyped name, a layer past the last, an unrelated entry): the graph would never read it and it would train nothing. This qkv-only hook with a scale of 1 and no dropout is `Gpt2Tape.forward`, and it is kept unchanged. [LoRA adapters](lora.md) (#41) generalize it: `forward_lora` takes a `LoraSpec` that selects the qkv, out, up and down projections of chosen layers and scales the update by alpha/rank. Gradients of these entries pass through every later frozen block.

## Nothing to train

`gpt2_backward(t, mut ps, loss)` is `GradTape.backward`, refused with `Gpt2TapeError.NoTrainable` when the set has no entry. A set whose entries the graph would not read never reaches it: `forward` refuses it with `UnknownParam`. `gpt2_step(mut opt, mut ps)` is `Optimizer.step`, refused with `NoTrainable` when every entry is frozen with `Optimizer.freeze` or there is none, and changes nothing then. `Gpt2TapeError.message` says what to do: add adapter entries and leave one unfrozen. A frozen adapter entry keeps its value and moments and is left out of the clipping norm (`Optimizer.freeze`, [optimizers](optimizers.md)).

## Tolerances

Fixed in [`gpt2_tape_tests.blood`](../gpt2_tape_tests.blood) before the first comparison: logits 2e-5 and loss 1e-5 against the frozen CPU forward (`GPT.forward`, `objective`), the bounds of [`GptTape`](composable-gpt.md#tolerances). They are not loosened. Gradients go through `GradCheck` with its defaults, including a counterexample that scales the gradient by 1.5 and must fail.

Two kinds of fixture, decided by the owner after a float64 reference (the [record](../benchmarks/gpt2-tape-141/README.md)) showed that the earlier 1.3e-4 difference was FP32 rounding and not a bug:

- **Realistic fixture, bound 2e-5, criterion 1.** GPT-2-small shape with `Gpt2Tape.init_flat` as it is: GPT-2's scales, gains 1, biases 0. The tape and the frozen forward must agree within 2e-5 on the logits and 1e-5 on the loss at 128 positions. A control with nonzero biases (up to 0.02) and gains not all 1 (up to 0.05 away) holds the same 2e-5 and must move the logits by more than 10 times the bound, so the fixture still exercises biases and gains. The 2e-5 is never widened.
- **Stress fixture, recorded.** The same weights with a periodic offset of up to 0.02 on every entry, which drives the residual stream to hundreds. One FP32 step of a value near 537 is 6e-5, so an absolute 2e-5 between two FP32 forwards is out of reach there. The check is instead that the tape forward and the frozen forward each stay within a bound `B` of a float64 forward of the same weights.

### The stress bound, derived before the run

`e` is 2^-23, the FP32 machine epsilon. `L` is the number of layers and `W` the width. Measured on the float64 reference: `S`, the largest absolute value of the final residual stream; `sigma`, the smallest row standard deviation of that stream; `R`, the largest 2-norm of a token embedding row (the head). `G` is 1.02, the largest norm gain of the fixture.

1. Each of the 2L residual additions rounds the stream by at most `e*S/2`. The roundings inside a block (projections, attention, GELU) are allowed the same again, so each addition carries at most `e*S`. The error of any stream element is at most `2L*e*S`. This is an assumption of the model, and the run tests it.
2. The final layer norm divides by the row standard deviation (at least `sigma`) and multiplies by a gain (at most `G`): an element of its output is off by at most `2L*e*S*G/sigma`, and the row by at most `sqrt(W)` times that in the 2-norm.
3. A logit is that row times a token embedding row, so by Cauchy-Schwarz it is off by at most

   `B = 2L * e * S * G * sqrt(W) * R / sigma`.

The formula was committed before the run that checks it, but not before every measurement: the first float64 probe had already shown the two forwards 5.9e-5 and 8.8e-5 from float64, and the values of `S`, `sigma` and `R`, when it was written. The factor 2 for the roundings inside a block is an assumption that this run tests, not a proof, and the model leaves out amplification through attention and softmax and the error of the row standard deviation.

The script prints `B` from the measured `S`, `sigma` and `R` and fails when either forward is further than `B` from float64. The difference between the two forwards is recorded, not bounded on its own (at most `2B`). The rounding of the head product is not in the model. If a run fails, it is reported: `B` is not changed afterwards.

## Checks

- `gpt2_tape_tests.blood` runs in CI with `build.ps1` on a model of 2 layers, 128 channels and 300 tokens (and 1 layer of 64 channels at 1024 positions). It covers the logits and loss against the frozen forward at contexts 40 and 128 and a changed weight that must differ; the unperturbed `init_flat` weights and the same with nonzero biases and gains at 2e-5, where the biases and gains must move the logits; the refusals; the 1024-position table, causality and gradients at 1024; adapter gradients against finite differences; both fused nodes; no gradient for and no change of the model; the frozen adapter entry; and `NoTrainable`.
- [`verify/gpt2_tape.ps1`](../verify/gpt2_tape.ps1) runs GPT-2 small shape with generated weights at the contexts 128 and 1024 with a rank 8 adapter on every layer. Up to 128 positions it compares logits and loss with the frozen forward under the same bounds, on `init_flat` weights (6.7e-6 measured) and on the control with biases and gains (5.7e-6). It then runs the stress fixture against a float64 forward, in its own process, within the bound `B` above (measured 5.9e-5 for the tape and 8.8e-5 for the frozen forward, `B` 3.1e-4). At 1024 positions it is a smoke check only: the loss and every adapter gradient must be finite and every adapter entry must have a gradient, with no reference (BTP1 stores 128 positions, so the table is generated); causality at 1024 positions is tested on a 1-layer model in `gpt2_tape_tests.blood`. It is outside CI: it needs several GB. `-Small` checks the script on the tiny shape. No PyTorch program is part of it.

## Limits

CPU only, one thread. No CUDA ([#143](https://github.com/tribaxat/blood-torch/issues/143)). No rotary or Llama-style blocks, no tokenizer, no full fine-tune. The worker does not expose the model. A model file with more than 128 positions is [BTP2](btp2.md): `btp2_load` (in `runtime/btp2_file.blood`, staged with the root modules, not part of the installed library) returns `flat` and the position table for `Gpt2Tape.with_positions`. BTP1 is unchanged.
