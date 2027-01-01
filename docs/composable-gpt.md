# A composable GPT beside the specialized trainer

This API is new in 0.5.0. [`gpt_tape.blood`](../gpt_tape.blood) builds the current small byte model (`gpt.blood`) from the [tape](autograd.md), the [layers](layers.md), a [`ParamSet`](parameters.md) and an [`Optimizer`](optimizers.md). The model operations use public calls. Reserving tape storage and rolling back failed calls use private internals. The specialized CPU trainer is the reference and is unchanged. The worker, the presets and every file format still use it alone. A GPT-2-shaped model with absolute positions and a frozen backbone is [a separate model](gpt2-tape.md).

```blood
let g = bloodtorch.GPT { layers: 2, width: 64 }
let flat = g.init(7)                                  // or the weights of a checkpoint
let built = bloodtorch.GptTape.new(g,flat)?           // (model, ParamSet)
let t = bloodtorch.GradTape.new(true)
let loss = built.0.loss(mut t,built.1,ids,targets,128)?   // ids: rows*128 tokens
t.backward(mut built.1,loss)?
let opt = bloodtorch.Optimizer.new(built.1,.Adamw,.Constant { rate: 0.003 },0.05,.Some(1.0),0.95)?
let norm = opt.step(mut built.1)?
built.1.zero_grad()
```

## What is composed

`GptTape.forward(mut t, ps, ids, time)` returns the logits `[rows, time, vocab]` for `rows*time` ids, `rows` being sequences of `time` tokens. `loss` adds the mean cross-entropy over all targets. Per layer, with `x` of shape `[rows, time, width]`:

| Step | Calls |
| --- | --- |
| Embedding | `Embedding.forward`, reshaped to `[rows, time, width]` |
| Attention input | `LayerNorm` `ln1`, `Linear` `qkv` to `[rows, time, 3*width]`: q, k and v of every head side by side, heads 32 channels wide, as in `GPT.forward` |
| Attention | One node of `gpt_tape.blood` for the whole step from `qkv` to the merged heads: rotary on q and k (not v), scores `q.k/sqrt(32)` of each head, causal softmax, weighted sum of v. See [the fused nodes](#the-fused-nodes). |
| Residuals | `add` of the input to the attention output, and again to the MLP output |
| MLP | `LayerNorm` `ln2`, `Linear` `up` to `4*width`, GELU (the exact erf form, one fused node), `Linear` `down` |

After the last layer: `LayerNorm` `ln_f`, then `matmul` with the transpose of the embedding table. **The head is the embedding table**: one `ParamId` used by `t.param` twice, so its gradient is the sum of the embedding use and the head use, and the set counts it once. There is no head bias, no learned position table and no memory.

## The fused nodes

Attention checks the projection's rank and exact `[rows, time, 3*width]`
shape before accessing the data. A mismatched projection returns
`TapeError.Tensor` with `Rank` or `Length`. A failed `GptTape.forward` or
`GptTape.loss` drops nodes added during the call and preserves the
existing graph. Target errors still follow forward validation. The
loss uses the same [overflow handling](layers.md) as ordinary cross-entropy.

Three steps are one tape node each, recorded with `GradTape.custom` (a public call, so an external project could write them too; the functions are file-private in `gpt_tape.blood`). Each has its own backward rule that adds into the gradient, and each is covered by `GradCheck` and by a comparison with the composition it replaced (`gpt_tape_tests.blood`). The model matches the specialized trainer under the bounds below as before.

| Node | Replaces | What it keeps for backward |
| --- | --- | --- |
| Attention of a layer | `reshape`, three `slice` and `permute`, two `rotary`, `transpose`, `matmul`, `mul`, `add` of a mask, `softmax`, `matmul`, `permute`, `reshape` (about 15 nodes and copies) | The copy of `qkv` with q and k rotated, and the probabilities of each head as the lower triangle only |
| GELU | `GradTape.gelu`, whose backward computed the erf and the exponential again | The slope of every element, as the specialized trainer does |
| Loss | `GradTape.cross_entropy`, whose backward computed the exponentials again | `exp(x-peak)` of every logit and `1/sum` of every row, the labels as f32 |

The attention node visits only the pairs of a token and the tokens up to it. Per query it takes the scores in the order of the old matrix product, scales them, subtracts the peak, sums the exponentials in f64 and scales the probabilities once, and adds the weighted values one key at a time (the matrix product added them in another order), so a forward value can differ from the composition by a rounding of about two ulp, which the tests bound by `2e-6` of the largest value (a masked entry was exactly 0 and added nothing). Backward computes `dp = g.v`, `ds = p*(dp - sum(p*dp))*scale` with that sum in f64, `dq += ds*k`, `dk += ds*q`, `dv += p*g`, then turns q and k back. It sums in another order than the composition too, so a gradient differs by a rounding, compared to `2e-6` of the largest gradient. A rule cannot name a failure ([extending](extending.md)), so if backward cannot allocate the gradient of a fused node, the tape reports `TapeError.CustomCount` instead of the allocation error. A tape that does not record keeps none of it.

`softmax` and `rotary` stay public tape operations with their tests, but the composed GPT no longer calls them.

## Parameter names and the flat vector

`GptTape.flat` rechecks the model configuration before computing lengths
or offsets, including when public fields were edited after construction.
An unsupported configuration returns `GptTapeError.Config`. Value and
gradient export reserve the part list once and copy each entry in bulk.

`GptTape.new(g, flat)` registers these entries, in this order, which is the order of `ps.ids()` and of `Optimizer.save`:

| Entry | Shape | Flat vector (`GPT.init` layout, `w` = width, `base` = `g.start(i)`) |
| --- | --- | --- |
| `wte.table` | `[vocab, w]` | `[0, vocab*w)`, same order |
| `h<i>.ln1.gamma`, `h<i>.ln1.beta` | `[w]` | `base`, `base+w` |
| `h<i>.ln2.gamma`, `h<i>.ln2.beta` | `[w]` | `base+2w`, `base+3w` |
| `h<i>.qkv.weight`, `.bias` | `[w, 3w]`, `[3w]` | see below, offset `base+4w` |
| `h<i>.out.weight`, `.bias` | `[w, w]`, `[w]` | offset `base+4w+3w(w+1)` |
| `h<i>.up.weight`, `.bias` | `[w, 4w]`, `[4w]` | offset after `out` |
| `h<i>.down.weight`, `.bias` | `[4w, w]`, `[w]` | offset after `up` |
| `ln_f.gamma`, `ln_f.beta` | `[w]` | `g.start(layers)`, `+w` |

Offsets are those of `GPT.block(i)`. **A dense layer is transposed.** The flat vector stores a layer as `outputs` rows of `inputs` values, then the bias. The tape's `Linear` wants `[inputs, outputs]`. So `weight[i][j] == flat[offset + j*inputs + i]`, and the bias is `flat[offset + inputs*outputs + j]`. Everything else is a straight copy.

| Direction | Call |
| --- | --- |
| flat to named | `GptTape.new(g, flat)`, or `ps.load_from(GptTape.new(g, flat)?.1)` to overwrite a set. Refused with `Config` (memory, absolute positions, another epsilon, a size outside `GPT.shape_error`) or `Length { expected, actual }` before anything is allocated. |
| named to flat | `m.values_flat(ps)` and `m.grads_flat(ps)`. For any other per-entry data, such as moments read from `Optimizer.save`, `m.flat(parts)` takes one vector per entry in registration order, each in the shape order of its entry, and puts them back in the flat layout. A wrong entry count or length is `Length`. |

A round trip is exact, bit for bit (tested), and one named element moves one flat element (tested for the transposed index).

## Operations added

Two operations were missing. Each is one node with its own backward rule, in [`attention_ops.blood`](../attention_ops.blood) and `TapeOp.Softmax` and `TapeOp.Rotary`. Both skip a parent that needs no gradient (its buffer is empty), add into gradients and never overwrite them, and were tested with an input used twice (`y + x`, weighted, summed) under `GradCheck`.

| Call | Result | Backward |
| --- | --- | --- |
| `t.softmax(ps, x)` | `exp(x-peak)/sum(exp(x-peak))` over the last axis, `peak` the row maximum, the sum in f64. A `-inf` entry is exactly 0 and costs no exponential. A row of only `-inf`, or any NaN, gives NaN. | `dx = y*(g - sum(g*y))` from the node's own value `y`, nothing recomputed. A masked entry gets 0, not NaN. |
| `t.rotary(ps, x, head)` | `x` is `[.., time, channels]`, `head` an even divisor of `channels`. Each adjacent pair `(2j, 2j+1)` inside a group of `head` channels turns by `time_index / 10000^(j/(head/2))`: `a' = a*cos - b*sin`, `b' = a*sin + b*cos`. The angles are computed in f32 as `attention.blood` computes them. | The inverse rotation, the transpose of the forward one. |

**Why they are nodes and not compositions.** Softmax from `max`, `sub`, `exp`, `sum` and `div` has no `exp` node, and a composition that stores `exp` and the sum keeps three full-size intermediates per attention matrix instead of one, and does not keep the order of operations that makes a shift of 1e4 harmless. Rotary as a batched matrix product with a per-position `[32, 32]` rotation does 32 times the arithmetic for the same result, and as slices, products and sums it needs a pair-swap that has no operation here. The composed GPT uses neither: its attention is [one fused node](#the-fused-nodes).

Refusals, before any allocation and with the tape unchanged: `softmax` of a scalar is `Rank { rank: 0 }`, of an empty last axis `Length { expected: 1, actual: 0 }`; `rotary` of fewer than two axes is `Rank`, of a `head` that is zero, odd or does not divide the channels `Length { expected: head, actual: channels }`; an unknown `Var` is `UnknownVar`.

## Changes to shared operators

This model is the first realistic load on the tape. The fixes below are small, keep every result and error, and are covered by the existing tests and the three added at the end of `gpt_tape_tests.blood`.

| Where | Before | Now |
| --- | --- | --- |
| `TensorView.to_tensor` (every view node of the tape copies through it) | One checked `Layout.position` per element. | One run along the last axis at a time, with the storage position of its start moved by the outer steps. The copy of a view node was several times faster in isolation. |
| `tape_scatter` (backward of every view node) | One `tape_next` call per element. | The same run walk. |
| `tape_back_matmul_b` | A batch times one matrix (`[B,T,k] x [k,n]`) made `B` products of `[k,n]`, then summed them. | One product of `[B*T, k]` transposed with `[B*T, n]`, no batch of results and no sum. The result is the same sum in another order. |
| `GradTape.backward_with` | A zero buffer for every node that needs a gradient, before the first rule ran. | A buffer is made when the first rule adds into it, and freed when its node is passed on. The peak holds the gradients in flight, not those of the whole graph. Results are unchanged, and a refusal still happens before any buffer exists. |

## Tolerances

Committed in the first lines of `gpt_tape_tests.blood` before any comparison ran. f32 has unit roundoff 2^-24 = 6e-8. Both trainers use f32 values. The tape adds in f64 where the specialized trainer adds in f32 (layer-norm statistics, softmax denominators, reductions), so they differ by a few roundoffs per stage. A dot product of `n` terms is off by about `sqrt(n)` roundoffs in practice and `n` at worst, and a value passes through about a dozen such stages. With `n <= 256` that is `12*16*6e-8 = 1.2e-5` relative to the sum of absolute terms as a pessimistic figure and 3e-6 as a typical one.

| Quantity | Bound | Why |
| --- | --- | --- |
| Logits | 2e-5 absolute | The pessimistic figure, for logits below 3 |
| Loss | 1e-5 absolute | A mean of row losses, each moved by at most about twice the largest logit error |
| Each gradient, per named parameter | `1e-4 * max abs` of that parameter in the specialized result | A few times the pessimistic figure: the backward chain is longer and weight gradients sum over every row. A wrong rule moves its parameter by 1e-1 or more. |
| First and second moments, per parameter | 1e-4 and 2e-4 of the largest value | A moment is a weighted mean of gradients, a second moment of their squares |
| Weights after one update | `0.05 * rate` absolute | AdamW moves a weight by `rate*g/(sqrt(v)+1e-8)`. The step does not depend on `g` unless `abs(g)` is below about 1e-7, and then it is bounded by `2*rate`. Rounding differences of about 1e-11 in such gradients give about 1e-3 of `rate`. |
| Same gradients through `Optimizer` and `AdamW.update` | exact | Same arithmetic per element |
| Free-running updates (each trainer on its own weights) | loss 1e-4, weights `0.05 * rate` per update | Weight differences feed back into later gradients |
| Future-token isolation, inference against recording | exact | A masked probability is exactly 0 |
| Hand values | 1e-6 | |

The tests pass with a wide margin for the gradients and moments (about 1e-6 against 1e-4 in the cases run) and about half of the bound for the largest logit difference seen (after the second free-running update). The weight difference is about 1% of `rate` per update in these shapes, from the sensitivity above. The weight bound is a property of the committed shapes, not a general one: a probe with 3 layers, width 96 and a context of 9 had gradients within 4e-6 of the largest, yet a first-update weight difference of 8.5% of `rate`, because AdamW's step is close to a sign for gradients near zero. That bound is not a model error and is not loosened here; it is the weakest of the bounds. The cases use scaled `GPT.init` weights (times 8, gains and shifts moved off 1 and 0) so that attention is not uniform. Their gradient norm is above the clip limit 1, so the clipped update is compared. One case turns clipping off in both trainers (`AdamW.apply` with `clip_norm` false and `Optimizer` with no clip), so the update without the clip scale is compared too. One case has a context of 128.

## Running it from your own project

[`examples/gpt`](../examples/gpt/main.blood) is a package that uses public functions only. It builds `GptTape` from `GPT.init` (two layers, width 64), trains eight AdamW updates on generated bytes (row `r` is `(7r + 5j) mod 251`, the target is the next byte), saves the `ParamSet` with `ParamSet.save` and prints the first and last loss. A second process builds the model from other initial weights, loads the file and compares every logit of the first batch bit for bit.

The program refuses to overwrite its outputs, so delete `model.bin` and `logits.bin` before a second run. In a new project, add the library (`blood pkg add github:tribaxat/blood-torch --rev <sha> --name bloodtorch --caps Scheduler`), copy `main.blood` and set the entry to `gpt_demo.main`; `verify/examples.ps1` does exactly this.

```powershell
blood build gpt_demo.main --release -o gpt.exe
Remove-Item -ErrorAction SilentlyContinue model.bin, logits.bin
./gpt.exe save model.bin logits.bin
./gpt.exe load model.bin logits.bin
```

[`verify/examples.ps1`](../verify/examples.ps1) runs this and the classifier example from new projects: `-Revision <sha>` depends on a pushed revision, `-Local` on a copy of the checkout.

## Checks

```powershell
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File verify/tensor.ps1
.tools\bin\blood.exe test -k composed           # after the session setup in docs/stack.md
```

`gpt_tape_tests.blood` covers: the fused attention, GELU and loss nodes against the compositions they replaced, in value and gradient, and under `GradCheck`; hand values, `-inf` handling, a shift of 1e4, refusals and `GradCheck` of `softmax` and of `rotary` (two head widths); the flat to named and named to flat maps and their refusals; the whole model against the specialized trainer for logits, loss, every gradient, both moments and the weights after an update, in four shapes (two layers and one head with several rows, two heads and three rows, a context of 2, a context of 1), a context of 128 and an update without clipping; four synchronized updates; four free-running updates; the same gradients through `Optimizer` and `AdamW` bit for bit; a future token changing no earlier logit in any row, with a row alone equal to the same row in a batch and the inference tape equal to the recording one; tied accumulation against a model with a separate head entry; `to_tensor` over permuted, sliced, stretched, scalar and empty views; and the gradient of a matrix shared by a batch. The tests of [threads](#threads) are listed there.

## Threads

`GptTape.parallel_backward(mut ps, ids, targets, time, groups)` computes what `loss` and `backward` compute on one tape, with the rows split into `groups` runs of whole rows. Each run has its own tape and is one task. It returns the loss and adds the gradient into `ps`. It does not clear the gradients or take a step. The caller provides the scheduler, as for `parallel_gradient`, and a package that provides `PoolTasks` needs the `.Scheduler` capability.

```blood
// built and opt as in the first example, ids and targets of rows*128 tokens
provide { std.tasks.PoolTasks } {
    let loss = built.0.parallel_backward(mut built.1,ids,targets,128,8)?
    let _ = opt.step(mut built.1)?
    built.1.zero_grad()
}
```

| Topic | Contract |
| --- | --- |
| Split | Run `i` takes rows `i*rows/groups` up to `(i+1)*rows/groups`. Its backward seed is its share of the rows, its loss is weighted by the same share, and the runs are added in run order. Each run's loss is the mean over its own rows, so the weighted sum is the mean over the batch. |
| Counts | `groups` 0 and 1 take the single-thread path. More groups than rows means one row per run. |
| Bits | Groups 0 and 1 give the bits of `loss` and `backward` on one tape. For a count above 1 each run is computed alone and the runs are added in run order, so the bits do not depend on the scheduler. The tests compare `Tasks.Deterministic` with `PoolTasks` at the pool width of the test machine. These bits differ from one tape by roundings. `groups` therefore belongs to the training recipe: a run resumed with another count follows another rounding path. Checkpoints do not record it. |
| Refusals | A time of 0 or above 4096, ids that are not whole rows, and targets of another length take the single-thread path, which refuses them. If a run refuses, the whole batch is computed once more on one tape and its refusal is returned, so the error and its position are those of `loss` and `backward`. A refusal adds nothing. |
| Memory | The runs' tapes together hold the activations of the whole batch, as one tape does. In the [#99 threads record](../benchmarks/composable-gpt-threads-99/README.md) the peak resident size rose from 58.27 to 61.97 MB at context 128 and from 7.53 to 10.59 MB at context 32. Until the runs are added, each run also holds one gradient per parameter node: two for the tied embedding table, one for every other entry. A refusal by a run costs one more pass of the whole batch on one tape. |

`gpt_tape_tests.blood` checks the one-group bits, equal bits under `Tasks.Deterministic` and 20 repeats under `PoolTasks` for 2, 3, 4 and 8 groups over five rows, the distance to one tape, accumulation onto existing gradients, and eight refusals against those of one tape.

For a model of your own, use the two calls `parallel_backward` is made of. [`GradTape.backward_parts`](autograd.md#semantics) returns the gradients of one tape as parts without writing them, and `ParamSet.add_parts` adds them. Build one tape per run inside `std.tasks.par_map`, seed each root with its run's weight, and add the parts in run order after every run succeeded. The library has no generic version that takes the model as a closure: Blood 0.0.25 refuses a closure parameter used inside a task (`worker_violation` at build time, although `blood check` accepts it).

## Measuring

On the four-layer, width-128 model with eight rows of 128, [protocol v3 at d5e579f](../benchmarks/pytorch-comparison-91-101/README.md) measured 237.08 and 237.53 ms for one composed update on one thread, against 270.62 and 270.42 ms for the dedicated trainer on one thread. At defaults only the dedicated trainer splits rows across groups. It took 54.77 and 52.97 ms. See the [matched rows](../benchmarks/pytorch-comparison-91-101/before-after.csv) for the earlier [#88 revision](../benchmarks/pytorch-comparison-87-90/README.md). The timing includes AdamW and excludes evaluation.

The [combined branch at 4e80dcb](../benchmarks/composable-gpt-88/README.md)
took 0.65–0.72 times the specialized update time across the three
single-thread cases. The composed model still had more heap traffic
and a larger resident peak. The report pairs both trainers' time and
memory with the original run.

The [#99 allocation profile](../benchmarks/gpt-allocations-99/README.md)
reports the results by stage and the warm update totals.

The [#99 threads record](../benchmarks/composable-gpt-threads-99/README.md)
at `c4a20de` times both trainers on one thread and split into task
groups. With eight groups at context 128 the composed update took
22.913 and 19.931 ms in two runs, against 94.797 and 87.981 ms on one
tape and 20.927 and 19.365 ms for the specialized trainer split the
same way. Across the three cases the split composed update took
0.88–1.14 times the split specialized one.

Against PyTorch, [protocol v4](pytorch-comparison.md#version-4) times
the same split as `composed_groups`. In [two runs at 714ffee](../benchmarks/pytorch-comparison-v4-99/README.md)
the four-layer, width-128 update with eight groups took 54.93 and
55.74 ms, against 39.66 and 40.31 ms for eager PyTorch with eight
threads and 60.20 and 60.92 ms for compiled PyTorch. It was faster than
eager PyTorch at 16 rows of 32, equal at 16 rows of 128 and slower at
4 rows of 512.

For #99 the script adds `stages.csv` to the existing protocol. On the
untimed first-update control, record node count and heap calls and bytes
for the composed forward including tape creation and loss, backward, and
optimizer step. Exclude the reference comparisons between those stages.
Compare these diagnostics separately from the existing warm update
counters and time windows. The timing and correctness rules stay the same.

After validating the embedding, the composed model reserves tape capacity
for the remaining nodes, including 26 per transformer block. This avoids
repeated growth. The [optimizer](optimizers.md) still checks a whole
update before committing it. A first [custom contribution](extending.md)
can supply the parent's gradient buffer. One tape still runs on one thread. [Threads](#threads) splits a batch over several tapes.

[`verify/gpt-benchmark.ps1`](../verify/gpt-benchmark.ps1) times one update of both trainers on one thread, and of both with the rows split into 8 task groups (`parallel_gradient` and `parallel_backward`, variants `spec8` and `comp8`), the same weights, ids and targets, with two warm-up windows and five sample windows per case, the order within a window rotating. Before the threaded variants were added the order alternated between the two single-thread variants. Before any timing it compares the first update and stops if the loss differs by more than 1e-5, any gradient by more than 1e-4 of the largest gradient of the same named parameter (the bound of the tests), or the weights differ by as much as the largest weight (a coarse sanity check only; the tests hold the weight bound). It also compares the first loss and gradient of `comp8` with those of `comp` by the same loss and gradient bounds. It records the pool width and the group count of each case, at most 8 and at most the rows, and refuses a pool of width 1. The heap counters see only the calling thread, so only `spec` and `comp` have heap records. Peak processes set up `spec` and `comp` as before and train the named variant. Runs before the threaded variants had two variants, an alternating order and three checks per case. Compare them with later runs by their `spec` and `comp` rows only, and note that the windows now have other neighbours. It records input hashes, source hashes, raw windows, bytes and calls requested from the heap by one warm update, and the peak resident size of one process per trainer. It is not run in CI. One run on a quiet machine is recorded in [benchmarks/composable-gpt](../benchmarks/composable-gpt/README.md): the composed update took 1.40 to 1.60 times as long as the specialized one, more at longer contexts. That run is of the model before the fused nodes above.

## Where the composed update is still slower or larger

Read from timing each node of a recorded update, on a shared machine, so as order only.

- **Matrix products.** Projections and their gradients use the [blocked CPU kernels](operators.md#which-layout-takes-which-path). A tape runs these operations on one thread, also inside a group of [`parallel_backward`](#threads).
- **Bias adds and gradients.** Every bias add is a node with its own output, and its gradient is a reduction over the rows through the f64 column path of `op_reduce`, one conversion and add per element.
- **Custom nodes.** A rule returns a gradient tensor. The tape can adopt its storage for a first contribution, with a pass to preserve signed zero. It adds subsequent contributions to the parent's buffer.
- **Attention is not blocked.** The kernel walks the keys of a query one by one over the whole context, as the specialized trainer does, so at long contexts it is bound by reads of k and v that no longer fit in cache.
- **Layer norm** recomputes its statistics in f64 in the backward pass, as documented in [layers](layers.md).
- **Parameter digests.** A recording tape reads the whole parameter at registration, when a forward operation consumes the leaf and again during backward validation. This cost grows with the parameter count.
- **Peak size.** A tape keeps every forward value, so the composed update holds the activations of all layers at once. Per layer that is a few copies of `[rows, time, width]` and `[rows, time, 4*width]` and the packed probabilities (`rows*heads*time*(time+1)/2` floats), no longer four full squares.
