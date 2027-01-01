# A frozen GPT-2 on the tape

[`gpt2_tape.blood`](../gpt2_tape.blood) runs a GPT-2-shaped model on the [tape](autograd.md) with every backbone value frozen, so that an adapter can train over it on the CPU. It is a library API for #41 to build on. The worker, the presets and every file format are unchanged: the worker still refuses `step`, `fit` and `save` on a frozen BTP1 model, and no CUDA or Vulkan path exists for it.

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

The model reads the set `ps` for the entries `h<i>.qkv.lora_a` `[width, rank]` and `h<i>.qkv.lora_b` `[rank, 3*width]` of layer `i`, and adds `(n1.a).b` to the qkv projection when both exist. One of the two alone is `TapeError.UnknownParam`, and so is any entry of the set that is not such a matrix of a layer of the model (a mistyped name, a layer past the last, an unrelated entry): the graph would never read it and it would train nothing. This is the smallest hook to run an adapter through the frozen blocks, with no scale and no dropout. #41 can keep or replace it. Gradients of these entries pass through every later frozen block.

## Nothing to train

`gpt2_backward(t, mut ps, loss)` is `GradTape.backward`, refused with `Gpt2TapeError.NoTrainable` when the set has no entry. A set whose entries the graph would not read never reaches it: `forward` refuses it with `UnknownParam`. `gpt2_step(mut opt, mut ps)` is `Optimizer.step`, refused with `NoTrainable` when every entry is frozen with `Optimizer.freeze` or there is none, and changes nothing then. `Gpt2TapeError.message` says what to do: add adapter entries and leave one unfrozen. A frozen adapter entry keeps its value and moments and is left out of the clipping norm (`Optimizer.freeze`, [optimizers](optimizers.md)).

## Tolerances

Fixed in [`gpt2_tape_tests.blood`](../gpt2_tape_tests.blood) before the first comparison: logits 2e-5 and loss 1e-5 against the frozen CPU forward (`GPT.forward`, `objective`), the bounds of [`GptTape`](composable-gpt.md#tolerances). They are not loosened. Gradients go through `GradCheck` with its defaults, including a counterexample that scales the gradient by 1.5 and must fail.

The claim above is for the generated small model of the tests. At GPT-2 small size with the generated weights of [`verify/gpt2_tape.ps1`](../verify/gpt2_tape.ps1) the logits bound of 2e-5 is **not met**: the tape and the frozen forward differ by 1.3e-4 for logits up to 8.5. The script keeps the bound and fails. A float64 reference forward of the same weights, compared layer by layer, shows no wrong operation: the tape is 5.9e-5 from the float64 logits and the frozen forward 8.8e-5, and their hidden states stay close to the float64 values at every layer. The cause is f32 rounding in sums of up to 3072 terms over 12 layers, made large by the weights of the script (their residual stream reaches 537, so 1 ulp is 6e-5). With the same shape and unperturbed GPT-2-scale weights (residual stream up to 1.3, logits up to 2.8) the two agree to 6.7e-6. The [record](../benchmarks/gpt2-tape-141/README.md) holds the revision, hashes, raw outputs, the float64 evidence and the failed first run.

## Checks

- `gpt2_tape_tests.blood` runs in CI with `build.ps1` on a model of 2 layers, 128 channels and 300 tokens (and 1 layer of 64 channels at 1024 positions). It covers the logits and loss against the frozen forward at contexts 40 and 128 and a changed weight that must differ; the refusals; the 1024-position table, causality and gradients at 1024; adapter gradients against finite differences; both fused nodes; no gradient for and no change of the model; the frozen adapter entry; and `NoTrainable`.
- [`verify/gpt2_tape.ps1`](../verify/gpt2_tape.ps1) runs GPT-2 small shape with generated weights at the contexts 128 and 1024 with a rank 8 adapter on every layer. Up to 128 positions it compares logits and loss with the frozen forward under the same bounds. At 1024 positions it is a smoke check only: the loss and every adapter gradient must be finite and every adapter entry must have a gradient, with no reference (BTP1 stores 128 positions, so the table is generated); causality at 1024 positions is tested on a 1-layer model in `gpt2_tape_tests.blood`. It is outside CI: it needs several GB. `-Small` checks the script on the tiny shape. No PyTorch program is part of it.

## Limits

CPU only, one thread. No CUDA ([#143](https://github.com/tribaxat/blood-torch/issues/143)). No rotary or Llama-style blocks, no tokenizer, no full fine-tune. The worker does not expose the model. A model file with more than 128 positions needs a new format version and a review: BTP1 is unchanged.
