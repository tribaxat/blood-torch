# LoRA adapters over the frozen GPT-2

[`lora.blood`](../lora.blood) trains low-rank adapters (LoRA) over the [frozen GPT-2 on the tape](gpt2-tape.md), on the CPU, and saves, resumes, unloads, merges and reloads them. This is stage 1 of [#41](https://github.com/tribaxat/blood-torch/issues/41): GPT-2 small through the [#141](https://github.com/tribaxat/blood-torch/issues/141) model. GPT-2 XL on a GPU is [#144](https://github.com/tribaxat/blood-torch/issues/144). It is a library API and a [check script](../verify/lora.ps1). The worker protocol, the presets, BTP1 and every other file format are unchanged: the worker has no adapter operation for it, and it still refuses `step`, `fit` and `save` on a frozen BTP1 model.

```blood
let g = bloodtorch.GPT { layers: 12, width: 768, vocab: 50257, absolute_head: 64 }
let m = bloodtorch.Gpt2Tape.new(g,flat)?                  // flat, tok: from a BTP1 file, see below
let spec = bloodtorch.LoraSpec { rank: 8, alpha: 16.0, projections: 15, first: 0, last: 12 }
let ps = bloodtorch.lora_init(g,spec,5)?                   // the only trainable entries
let opt = bloodtorch.Optimizer.new(ps,.Adamw,.Constant { rate: 0.01 },0.0,.Some(1.0),0.95)?
let loss = bloodtorch.lora_step(m,spec,mut ps,mut opt,ids,targets,time)?    // one update, returns the loss before it
let file = bloodtorch.lora_checkpoint(m,tok,spec,5,ps,opt)?                  // adapter and optimizer state, to resume
let only = bloodtorch.lora_save(m,tok,spec,5,ps)?                            // adapter only
```

## Specification

| What | Rule |
| --- | --- |
| Targets | `projections` is a sum of `LORA_QKV` (1), `LORA_OUT` (2), `LORA_UP` (4) and `LORA_DOWN` (8): the fused query, key and value projection, the attention output, the MLP up and the MLP down. `first..last` (`last` excluded) are the layers. Every selected projection of every selected layer has an adapter, and nothing else does: the embedding, the position table, the norms and the biases stay frozen. |
| Rank | `rank` in 1 to 256 and not above the width. `A` is `[inputs, rank]` and `B` is `[rank, outputs]` for a projection of `inputs` by `outputs` (qkv: 768 by 2304, out: 768 by 768, up: 768 by 3072, down: 3072 by 768 at GPT-2 small). |
| Scaling | `scale = alpha / rank`. A selected projection computes `y = x.W + b + scale * (x.A).B`. The same `alpha` at another rank keeps the size of the update. A `scale` of exactly 1 adds no node to the tape. |
| Initialization | `A` uniform in +-`1/sqrt(inputs)` from the seed (1 to 2147483646, the generator of `Random`), `B` zero. The adapter is the identity before the first update, bit for bit, and `A` gets a gradient as soon as `B` has moved. |
| Entries | `h<layer>.<qkv|out|up|down>.lora_a` and `.lora_b` in a `ParamSet`, in the order of layer, projection, `a` before `b`. `lora_fits` says whether a set is exactly that. |

`LoraSpec.error(g)` gives the reason a spec does not fit a model and is empty when it does. `lora_init` refuses such a spec, and a seed of 0, with `LoraError.Spec`.

`Gpt2Tape.forward_lora`, `loss_lora` and `lora_step` refuse (`TapeError.UnknownParam`, with the tape as it was) a set that does not hold every selected entry with its shape `[inputs, rank]` and `[rank, outputs]`, and one that holds any other entry. A rank in the entries that is not the spec's would silently change the scale, so it is refused too. The older `Gpt2Tape.forward` is the qkv-only adapter with a scale of 1 over any subset of the layers and is unchanged bit for bit.

## Gradients against a dense update

With `W' = W + scale * A.B`, the chain rule gives, for the gradient `G` of the loss with respect to the dense weight `W'`, `dA = scale * G.B^T` and `dB = scale * A^T.G`. The test in [`lora_tests.blood`](../lora_tests.blood) computes `G` without going through the adapter path: it merges the adapter into a second model and trains a full-rank adapter (`A` the identity, `B` zero, scale 1) on that merged weight, whose gradient of `B` is `G` exactly. It then checks the adapter's `dA` and `dB` of the first model against the two formulas within 1e-4 of the largest value of the matrix (the bound of [`GptTape`](composable-gpt.md#tolerances) for gradients), for the qkv, out and up projections of layer 1 of a two-layer model at rank 3 and scale 2. Counterexamples: half the scale, and the dense gradient of another entry, are not within the bound. The down projection has 256 inputs, which a full-rank adapter cannot match (rank is at most the width), so it is covered by the finite differences below only. `GradCheck` checks every entry of all four projections of layer 1 (1,024 values) against finite differences, with no kink, and a gradient scaled by 1.5 fails it.

## Files

### Adapter file, BTL1 version 1

Little endian. The file is identified by the magic `BTL1` (`42 54 4c 31`) followed by the version `1`. A reader refuses any other magic or version. Adding to the layout needs version 2.

| Bytes | Field |
| --- | --- |
| 4 | magic `BTL1` |
| 4 | version, 1 |
| 4 | flags: bit 0 set when the optimizer state follows, other bits must be 0 |
| 3 x 4 | layers, width and vocabulary of the base |
| 4 x 4 + 4 | projections, first layer, last layer (excluded), rank, `alpha` as FP32 bits |
| 8 | seed of the initialization |
| 32 | hash of the base (`Gpt2Tape.hash`) |
| 32 | identity of the tokenizer (`Tokenizer.identity`) |
| 8 + n | length and bytes of `ParamSet.save` (version 1, [parameters](parameters.md)) |
| 8 + k | length and bytes of `Optimizer.save` (version 1, [optimizers](optimizers.md)), k is 0 without state |
| 32 | BLAKE3 of all bytes before |

`lora_save` writes the adapter-only export, `lora_checkpoint` the same file with the state of the optimizer. `lora_load(bytes, model, tokenizer)` reads either. It refuses, in this order and with nothing allocated from a count in the file before the base and the tokenizer have matched:

| Fault | `LoraError` |
| --- | --- |
| Too short, its own hash does not match, another magic or version, an unknown flag | `Malformed { at }` |
| Another shape of base, or another hash of the weights | `Base` |
| Another tokenizer | `Tokenizer` |
| A spec that does not fit the model | `Spec` |
| Entries, shapes or order that are not the spec's, or a state that is not there when the flag says so | `Mismatch` or `Malformed` |

`LoraFile.resume(mut optimizer)` restores the optimizer of a file with state (`Mismatch` for an adapter-only file). The optimizer is built over the loaded set first, and the file's own configuration replaces the one it was built with.

### Identities

`Gpt2Tape.hash(model)` is BLAKE3 of a header (`BTG2`, layers, width, vocabulary, number of positions) and of every tensor as little-endian FP32 bits in the order of the struct: embedding, positions, each block, final norm. It follows every weight and the position table of the model as it is held. `Tokenizer.identity(tok)` is BLAKE3 of the external flag, the number of merges and the merge pairs in rank order. `lora_short` shows the first 8 bytes in hex for records; comparisons use all 32. Two models with the same weights have the same hash however they were loaded.

### Merged export

`lora_merge(g, flat, spec, ps)` returns the flat weights with `scale * A.B` added to every selected projection (the layout of `GPT.count` with `absolute_head` 64, each layer `[outputs][inputs]`). `lora_btp1(g, tok, flat)` writes them as a BTP1 file that the frozen model reader and `Gpt2Tape.new` take like any imported model. The merged model is another base, with another hash, and it runs without any adapter entry. An adapter made over the original base is refused on it (`Base`).

### Unloading

An adapter is a separate `ParamSet`, so unloading is dropping it: the model is read only, `forward` with an empty set is the frozen model, and `lora_eval` with an empty set is its loss. Nothing is undone because nothing was written.

## What the checks show

[`lora_tests.blood`](../lora_tests.blood) runs in CI with `build.ps1` on a model of 2 layers and 128 channels (64 for the gradient tests). Each behavior has a valid case and a counterexample: the spec and its refusals and the initialization, the zero `B` as the frozen base bit for bit and another alpha moving the logits, the gradients above, the selection and the refusals of `forward_lora`, the merged weights against the adapter forward within 2e-5 on the logits (a merge with another alpha is not), through a BTP1 file read by `frozen_model`, the hash of the base after a step, an evaluation, a save, a load and a merge, and after unloading the original predictions bit for bit (the hash does see one weight changed by 1e-7), resuming five steps as two plus three after a reload (bit-identical adapter, and not from an adapter-only file, which is refused and ends elsewhere), the file's refusals, and a held-out loss that falls by more than 1.0 nats on the fixture below and not at a rate of zero.

### The fixture

A rule over 16 symbols (token `100 + x`): the next token is `(5x + 3) mod 16`, in rows of 8 or 12 tokens. The training rows start at the even symbols and the held-out rows at the odd ones, so no held-out row is a training row. They do follow the same rule, and a bigram rule shares its transitions between rows: the check shows that the adapter learned the rule, and it does not show generalization to a new rule. The base weights are generated (`init_flat`), so its loss on the fixture is about the logarithm of the vocabulary.

### `verify/lora.ps1`

[`verify/lora.ps1`](../verify/lora.ps1) runs GPT-2 small (12 layers, 768 channels, 50257 tokens, 123,751,680 parameters, generated weights) with a rank 8 adapter (`alpha` 16) on all four projections of all 12 layers (1,179,648 values), in three processes that share a folder, so that the reloads are new sessions: `train` (40 steps of AdamW at 0.01 on 8 rows of 8 tokens), `reload` (adapter-only and merged files, refusals) and `resume` (the checkpoint of step 20 with its state, 20 more steps). It is outside CI and needs several GB (the run peaked at 1.9 GB and 2.3 GB resident in the two larger processes, with 0.5 GB files that it deletes). No PyTorch or Python is involved.

Measured at revision `ce3244d` with a clean tree and Blood 0.0.25, one run (the same values came out of an earlier run on the same code with a dirty tree; the raw output stays in the ignored `runs/` folder):

| Check | Bound (fixed before the run) | Measured |
| --- | --- | --- |
| Held-out loss, base to adapter | falls by at least 1.0 | 10.887 to 5.929 (train 10.804 to 4.996) |
| Hash of the frozen base after init, 40 steps, an evaluation, a save, a load and a merge | equal to the hash at the start | equal every time (`19dcd6e1ea6fc215`, first 8 bytes) |
| Predictions after unloading | equal to the original ones | maximum difference 0; with the adapter they differ by 11.9 |
| Adapter-only file in a new process | held-out loss equal to the trained one | 5.928776, equal |
| Merged BTP1 file in a new process | loss within 4e-5 of the adapter's, and unlike the base | 5.9287825 (difference 6.6e-6); logits differ from the base by 11.9 |
| Merged against adapter logits | 2e-5 | **7.4e-4, the bound fails**, see below |
| Another base, another tokenizer, a truncated file, a flipped byte | `Base`, `Tokenizer`, `Malformed`, `Malformed`; the unchanged file loads | as required |
| Resume from the step 20 checkpoint in a new process | adapter bytes equal those of the run that did not stop | equal (`0dfbdc4a460dcdbc`), 20 steps restored, 40 at the end |

**The merged logits do not agree to 2e-5 at GPT-2 small.** The check asserts the bound of imports (2e-5) on the logits of the merged model against the adapter forward, as the unit tests do on the tiny model (there 1e-6). At this size it fails: 7.4e-4, for adapted logits up to 12.0 (a relative 6e-5). The bound was written without a derivation for a trained adapter, and the run that fails is the result; it was not widened. The loss agrees to 6.6e-6, inside the 4e-5 that 2e-5 on the logits would imply, so the merge gives the same predictions in the sense of the held-out loss, and the logits differ by an amount that fits a rounding accumulated through 12 layers of an adapted model, like the stress fixture of [#141](gpt2-tape.md#tolerances). That is an explanation, not a proof: no float64 reference of the adapted forward was run. The owner decides whether the script should bound this difference against a float64 reference, as for #141, or only record it.

## Limits

CPU only and one thread, as the [frozen GPT-2](gpt2-tape.md#limits). Contexts up to 128 positions from a BTP1 file. The adapter targets the four linear projections only: no adapter on the embedding, the tied head, the norms or the biases, no dropout and no adapter stack. A merge of an adapter made with a position table longer than 128 rows needs the caller to keep that table: BTP1 stores 128 positions. The base hash and the tokenizer identity detect a different base or tokenizer, and BLAKE3 is not a signature: a file is not authenticated. Stage 2 (GPT-2 XL on one GPU, [#144](https://github.com/tribaxat/blood-torch/issues/144)) and a worker operation for adapters are not part of this.
