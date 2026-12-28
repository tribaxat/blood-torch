# Reverse-mode tape

This API is unreleased and is not used by the GPT library, the workers or any file format. It builds on [CPU tensors](tensor.md). Only `add` and `mul` of same-shape tensors exist, to fix the semantics that later operators reuse.

```blood
let ps = bloodtorch.ParamSet.new()
let w = ps.add(bloodtorch.Tensor.from_vec(Vec.filled<f32>(1,3.0),[])?)?
let t = bloodtorch.GradTape.new(true)
let x = t.param(ps,w)?
let loss = t.mul(ps,x,x)?          // w*w
t.backward(mut ps,loss)?            // ps.grad(w) is 6.0
ps.step_sgd(0.25)
ps.zero_grad()
bloodtorch.GradTape.release(move t)
```

## Pieces

| Name | Role |
| --- | --- |
| `ParamSet` | Owns the trainable tensors and one gradient tensor each. `add` returns a `ParamId`. |
| `GradTape` | Owns every intermediate value and, when recording, one op per node. `new(true)` records, `new(false)` is inference. |
| `Var` | Index of one node. `Copy`, valid for its tape until `clear` or `release`. |
| `TapeError` | Every refusal. Allocation failures arrive as `Tensor { error }`. End a `catch` with a general arm. |

Operations take the `ParamSet` because a parameter leaf is read from the set, not copied.

## Semantics

| Topic | Contract |
| --- | --- |
| Recording | Opt-in per tape. A tape made with `false` computes values only. It keeps no ops, no stamps and no digests, `backward` returns `NotRecording`, and a parameter node reads the set like a recording one, so no weight is copied. Values stay until `clear`, so clear between inference calls. |
| Seeds | `backward(mut ps, root)` seeds a root with exactly one element (any rank) with 1. Any other root gives `NonScalarRoot { len }`. `backward_with(mut ps, root, seed)` needs a seed of exactly the root shape, else `SeedShape`. |
| Accumulation | `backward` adds into `ps.grad(id)`. It never clears. Two passes give twice the gradient. A parameter used in several places, or registered twice, sums all its branches into one gradient. |
| Reset | `ps.zero_grad()` only. `step_sgd` does not clear either. |
| Repeated backward | The graph is kept after `backward`. Any number of passes are allowed until `release`. Gradients of intermediate nodes are scratch of one pass. |
| Release | `GradTape.release(move t)` frees every value. A later use of `t` is a compile error (`use_after_move`, checked by `verify/tensor.ps1`). `clear` empties a tape and keeps its mode and capacity. |
| Atomic | Reachability and parameter checks run first. Gradients are computed into scratch tensors and added to the set only at the end. A refusal leaves every gradient as it was. |
| Refusals before work | `NotRecording`, `UnknownVar`, `UnknownParam`, `Shape`, `SeedShape`, `NonScalarRoot` and `Stale` are all decided before any gradient buffer is allocated. A failed forward operation leaves the tape unchanged. |
| Updates between graphs | `ParamSet` is the optimizer's state. `step_sgd(mut ps)` writes values through `values_mut`. While the set is borrowed mutably nothing else can write it. |

## Owned, borrowed or versioned

- **Intermediate values are owned by the tape.** Nothing outside the tape can write them: `value` returns a read view, and the view blocks writes to the tape until its last use. No check is needed.
- **Parameters are versioned.** A parameter must change between graphs, so a borrow that lasted until `backward` would make `step_sgd` impossible, and a copy per graph would duplicate every weight. The leaf records the slot, shape, edit count and a digest of the values. `backward` compares them with the set it is given. A write between recording and `backward` fails with `Stale { param }` before any gradient is written.
- **Not borrowed for the whole graph on purpose.** A tape that held a view of the set would turn the same mistake into a compile error, but also forbid `step_sgd` while any tape is alive. The versioned design keeps the usual loop (build, backward, step, drop) and makes the one wrong order, step before backward, a typed error.
- **Tape release is move-checked.** Using a released tape does not compile.

### Mutation counter

`Tensor.edits()` counts calls of `Tensor.set` and `Tensor.values_mut`. Every write to tensor storage has to go through one of them, so a new write path must bump the count. Reads, views and `clone` do not bump it. A clone starts at its source's count.

### Holes and how they are closed

| Case | Result |
| --- | --- |
| Write through the set, `step_sgd` or a slice from `values_mut` after recording | Caught by the count. |
| Write and write back to the old value | Reported as `Stale`. The count is exact, the check is conservative. Record again. |
| Another `ParamSet` passed to `backward`, with a different value and the same count (a replaced set, or a clone edited as often) | Caught by the digest. |
| Another set with equal shape, count and values | Accepted. The values are the recorded ones, so the gradient is right. It adds into that set. |
| Other shape | Caught by the shape comparison. |
| A parameter that is not reachable from the root changes | Accepted. Only parameters in the graph of the root are checked. |
| A `Var` from another tape, or from this tape before `clear` | Not detected when the index is in range. A `Var` carries no tape identity. Out of range is `UnknownVar`. |
| A 64-bit FNV-1a collision in the digest, with an equal count | Possible and not handled. It needs a different tensor with the same count and the same hash. |

Cost: one pass over each parameter when it is registered and one when `backward` checks it.

### What cannot be observed

The heap counters only count up, so they cannot show live memory. The tests use them where they are exact (a refused backward allocates no gradient buffer), and read the process resident size to show that dropping 100 graphs of about 2 MB each leaves memory flat, with a control that keeps 40 graphs and is seen. An allocation failure inside `backward` cannot be provoked here. Its cleanup is by scope: scratch tensors are locals, and nothing is written to the set before the last allocation.

## Node representation and later operators

A node is a `TapeOp` variant. It names its parents by `Var` and holds its own attributes inline. A tensor that the backward rule needs and that is not a parent (a mask, a softmax result, a mean) is stored as one more node and referenced by `Var`, never as a hidden copy. Backward is one `match` over the variants that adds each parent's contribution into scratch gradients.

| Issue | Needed | Fits as |
| --- | --- | --- |
| #28 views, broadcast, reductions, matmul | Layout changes, axes, two saved inputs | `View { src, layout }`, `Broadcast { src, shape }`, `Sum { src, axes }`, `MatMul { a, b }`. `Layout` is `Copy`. Matmul saves its parents, which are already nodes. The shapes of the contributions are checked by the same scratch allocation. |
| #29 classifier | Relu, softmax cross-entropy with integer labels | `Relu { x }` reads the value of `x`. `CrossEntropy { logits, labels: Vec<u64>, probs }` owns the labels and refers to the probabilities as a node. `TapeOp` does not derive `Copy`, so owned payloads are allowed. |
| #32 GPT | Layer norm, GELU, attention softmax, embedding gather, dropout | Statistics and masks are extra nodes. `Embedding { table, ids: Vec<u64> }` scatters into the table's gradient. A parameter used twice, as in tied embeddings, already sums. |

What stays open for those issues, none of which changes the existing variants or the `Var`, `ParamSet` or `GradTape` API:

- A gradient is computed for every node, also for constants. Skipping them needs a flag per node.
- `backward_with` holds one gradient per reachable node. Freeing a node's gradient after its use is already done for interior nodes. Parameters keep theirs until the end of the pass.
- Operations take the set in each call. A layer function therefore takes `ps`, `mut t` and the `Var`s.

## Checks

```powershell
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File verify/tensor.ps1
```

`tape_tests.blood` holds the semantics tests. They cover hand-calculated values for a shared parameter, accumulation and reset, seeds and refusals, optimizer steps between graphs, each hole in the table above with a control, inference, allocation-free refusals and the resident-size test.
