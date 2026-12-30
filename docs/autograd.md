# Reverse-mode tape

This API is new in 0.5.0 and is not used by the GPT library, the workers or any file format. It builds on [CPU tensors](tensor.md) and the [operators](operators.md). Broadcasting arithmetic, reductions, batched matmul and the five view operations below exist, to fix the semantics that later operators reuse.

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
| Parts | `backward_parts(ps, root, seed)` is `backward_with` without its last step. It makes the same checks in the same order, writes nothing and returns one opaque `GradPart` per parameter node in node order, so a parameter registered twice gives two parts. `ps.add_parts(parts)` checks every part first, `UnknownParam` for a slot the set lacks and `Stale { param }` for a value whose shape or edit count changed, then adds them in order. `backward_with` is these two calls. A set with the same shapes and edit counts accepts the parts too. |
| Accumulation | `backward` adds into `ps.grad(id)`. It never clears. Two passes give twice the gradient. A parameter used in several places, or registered twice, sums all its branches into one gradient. |
| Reset | `ps.zero_grad()` only. `step_sgd` does not clear either. |
| Repeated backward | The graph is kept after `backward`. Any number of passes are allowed until `release`. Gradients of intermediate nodes are scratch of one pass. |
| Release | `GradTape.release(move t)` frees every value. A later use of `t` is a compile error (`use_after_move`, checked by `verify/tensor.ps1`). `clear` empties a tape and keeps its mode and capacity. |
| Atomic | Reachability and parameter checks run first. Gradients are computed into scratch tensors and added to the set only at the end. A refusal leaves every gradient as it was. |
| Refusals before work | `NotRecording`, `UnknownVar`, `UnknownParam`, `SeedShape`, `NonScalarRoot` and `Stale` are all decided before any gradient buffer is allocated. A failed forward operation (any shape or axis error of its operator arrives as `Tensor { error }`) pushes nothing and leaves the tape unchanged. |
| Updates between graphs | `ParamSet` is the optimizer's state. `step_sgd(mut ps)` writes values through `values_mut`. While the set is borrowed mutably nothing else can write it. |

## Owned, borrowed or versioned

- **Intermediate values are owned by the tape.** Nothing outside the tape can write them: `value` returns a read view, and the view blocks writes to the tape until its last use. No check is needed.
- **Parameters are versioned.** The leaf records the slot, shape, edit count and a digest of the values. A recording CPU tape checks these when a forward operation takes the leaf as an operand, including a custom input. Using a different set with a mismatched stamp returns `Stale { param }` before the node is recorded. Supplying the original set again at backward cannot hide the substitution. Backward rechecks all reachable leaves before writing any gradient. A value-only tape still reads the supplied set directly.
- **Not borrowed for the whole graph on purpose.** A tape that held a view of the set would turn the same mistake into a compile error, but also forbid `step_sgd` while any tape is alive. The versioned design keeps the usual loop (build, backward, step, drop) and makes the one wrong order, step before backward, a typed error.
- **Tape release is move-checked.** Using a released tape does not compile.

### Mutation counter

`Tensor.edits()` counts writes through `Tensor.set` and access through
`Tensor.values_mut` or a writable view. A successful [optimizer step](optimizers.md)
also counts one edit for each unfrozen parameter when it replaces the storage.
Reads, read-only views and `clone` leave the count alone. A clone starts
at its source's count.

### Holes and how they are closed

| Case | Result |
| --- | --- |
| Write through the set, `step_sgd` or a slice from `values_mut` after recording | Caught by the count. |
| Write and write back to the old value | Reported as `Stale`. The count is exact, the check is conservative. Record again. |
| Another `ParamSet` passed to `backward`, with a different value and the same count (a replaced set, or a clone edited as often) | Reported as `Stale` if the digest differs. |
| Another set with equal shape, count and values | Accepted. The values are the recorded ones, so the gradient is right. It adds into that set. |
| Other shape | Caught by the shape comparison. |
| A parameter that is not reachable from the root changes | Accepted. Only parameters in the graph of the root are checked. |
| A `Var` from another tape, or from this tape before `clear` | Not detected when the index is in range. A `Var` carries no tape identity. Out of range is `UnknownVar`. |
| Different values with the same shape, edit count and 64-bit digest | A collision can let a replacement pass undetected. Record a fresh tape when replacing a set. |

Both tapes use one private [tape_digest](../tape.blood) on the host. Sharing
the two-lane implementation keeps CPU and CUDA checks consistent and lets
CPU tests cover both. It reads the FP32 bits, including the sign of zero,
at registration and during validation. This non-cryptographic digest
cannot prove equality. An ordinary edit still changes the count independently.

The [digest test](../tape_tests.blood) flips each of the 32 bits at every
position in vectors of length 8 through 11. It also changes the sign of
each zero and tries every pair of sign flips and every swap, including
positions in different lanes and the final one to three elements.

### What cannot be observed

The heap counters only count up, so they cannot show live memory. The tests use them where they are exact (a refused backward allocates no gradient buffer), and read the process resident size to show that dropping 100 graphs of about 2 MB each leaves memory flat, with a control that keeps 40 graphs and is seen. An allocation failure inside `backward` cannot be provoked here. Its cleanup is by scope: scratch tensors are locals, and nothing is written to the set before the last allocation.

## Node representation and later operators

A node is a `TapeOp` variant. It names its parents by `Var` and holds its own attributes inline. A tensor that the backward rule needs and that is not a parent (a mask, a softmax result, a mean) is stored as one more node and referenced by `Var`, never as a hidden copy. Backward is one `match` over the variants that adds each parent's contribution into scratch gradients.

| Issue | Needed | Fits as |
| --- | --- | --- |
| #28 views, broadcast, reductions, matmul | Layout changes, axes, two saved inputs | Done. `View { src, layout }` covers reshape, permute, transpose, slice and broadcast. `Add`, `Sub`, `Mul`, `Div` and `MatMul` name two parents, `Sum`, `Mean` and `Max` one parent and a bit mask of axes. Saved tensors are the parents and the node itself, which are already nodes. See [Arithmetic, reductions and matrix products](#arithmetic-reductions-and-matrix-products). |
| #29 classifier | Relu, softmax cross-entropy with integer labels | `Relu { x }` reads the value of `x`. `CrossEntropy { logits, labels: Vec<u64>, probs }` owns the labels and refers to the probabilities as a node. `TapeOp` does not derive `Copy`, so owned payloads are allowed. |
| #32 GPT | Layer norm, GELU, attention softmax, embedding gather, dropout | Statistics and masks are extra nodes. `Embedding { table, ids: Vec<u64> }` scatters into the table's gradient. A parameter used twice, as in tied embeddings, already sums. |
| #34 operators from other packages | A node whose rule lives outside the library | `Custom { inputs, saved, devices, rule }`. The rule is a stored function and returns one gradient per input. The library checks the shapes and adds them. See [Extending](extending.md). |

What stays open for those issues, none of which changes the existing variants or the `Var`, `ParamSet` or `GradTape` API:

- `backward_parts` holds one gradient per reachable node that needs one. Freeing a node's gradient after its use is already done for interior nodes. Parameters keep theirs until the end of the pass.
- Operations take the set in each call. A layer function therefore takes `ps`, `mut t` and the `Var`s.

## Checks

```powershell
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File verify/tensor.ps1
```

`tape_tests.blood` holds the semantics tests. They cover hand-calculated values for a shared parameter, accumulation and reset, seeds and refusals, optimizer steps between graphs, each hole in the table above with a control, inference, allocation-free refusals and the resident-size test.

## View nodes

`t.reshape(ps, x, shape)`, `t.permute(ps, x, axes)`, `t.transpose(ps, x, a, b)`, `t.slice(ps, x, axis, start, end)` and `t.broadcast(ps, x, shape)` follow the rules of [views](tensor.md#views-slicing-and-broadcasting). A refusal arrives as `TapeError.Tensor { error }` (for example `Reshape`, `Range`, `Permutation`, `Broadcast`, `Axis`) before anything is pushed, so the tape is unchanged.

**A view node materializes.** A tape node owns its value as a `Tensor`, which is always contiguous and sole owner of its storage, so a node cannot alias its source. The node holds a copy of the viewed elements, in row-major order, and the `Layout` it was read through. Cost: forward time and memory of one output tensor per view node, also for a transpose and a reshape, and the expanded size for a broadcast (a `[1,768]` row stretched to `[4096,768]` holds 4096 rows). The source is not copied twice: a parameter leaf still reads the set, and the node is the only new allocation. A recording and an inference tape both pay this. A graph that wants fewer copies should apply a view to the smallest tensor, and broadcast as late as possible. Because the node is contiguous, a reshape after a permute is always valid, where `TensorView.reshape` of the strided view would be refused. Aliasing nodes would need a borrow from the tape into itself, which the ownership rules do not allow without making every node a holder of its source.

**One backward rule.** The gradient of a view node is the output gradient added, element by element, to the source position the layout names: `src_grad[layout.position(index)] += g[index]`, for every index of the output. This is the transpose of the forward copy and gives each case its rule:

| Operation | Effect of the rule |
| --- | --- |
| reshape, permute, transpose | A bijection, so each source element receives one value. |
| slice | Only the selected region is written. The rest of the source gradient stays 0. An empty slice writes nothing. |
| broadcast | Output elements on a stretched axis share one position, so their gradients add: the backward sums over the stretched axes. Stretching a length-1 axis to 0 sums nothing and gives 0. |

Scratch gradients are created as contributions arrive and added to the
set at the end. Staleness checks, atomic writes and seed validation apply
unchanged. Chained views are separate nodes and the rule is applied once per node.

## Checking a gradient

`GradCheck` (in `gradcheck.blood`) compares the gradient of any scalar function of a `ParamSet` with central finite differences. Any later operator can use it.

```blood
let ps = bloodtorch.ParamSet.new()
let w = ps.add(bloodtorch.Tensor.zeros([2,3])?)?
let report = (bloodtorch.GradCheck {}).run(mut ps, { (mut p: bloodtorch.ParamSet, grad: bool) -> f32 =>
    my_loss(mut p, grad) ?? std.f32.NAN })
assert report.ok()
```

`my_loss(ps, grad)` builds a fresh tape over `ps` and returns the scalar value. When `grad` is true it also runs `backward` or `backward_with`, which adds the gradient into `ps`. When `grad` is false it only returns the value (an inference tape is enough) and must not touch gradients. A closure cannot name a failure, so a failed forward pass returns NaN, and NaN fails every element.

| Setting | Default | Meaning |
| --- | --- | --- |
| `step` | 0.01 | Each element moves by `step * max(1, abs(x))` in both directions. |
| `abs_tol`, `rel_tol` | 0.001, 0.005 | An element passes when `abs(analytic - numeric) <= abs_tol + rel_tol * max(abs(analytic), abs(numeric))`. |
| `kink` | 0.25 | Slope jump that marks a nondifferentiable point, if its gap does not halve with the step. |

**Why these numbers.** The function is evaluated in FP32 (epsilon 1.2e-7). The rounding error of the quotient is about `epsilon * abs(loss) / (2 * step)`, which is 3e-4 for a loss of 100, inside `abs_tol`. The truncation error of the central difference is `step^2 / 6 * f'''`, zero for the linear view rules and about 1e-4 for a cubic with coefficients near 1. A smaller step makes rounding dominate, a larger one makes truncation dominate. Scale test inputs to magnitude about 1 and the loss to at most about 100, or widen the tolerances. The tolerance resolves relative errors of about 1%: a gradient scaled by 1.02 fails and one scaled by 1.002 passes (tested). A wrong rule is normally off by 100% of an element.

**Nondifferentiable points.** The checker also forms the two one-sided slopes. If they differ by more than `kink` and the gap does not halve (within 20%) when the step is halved (a smooth function's does), the element is counted in `kinks` and any analytic value between the one-sided slopes, widened by the tolerance, passes. This is the subgradient of `abs` or `relu` at 0 (any value in `[-1, 1]` or `[0, 1]`), and a value outside fails. A smooth function of any curvature is checked tightly, also where its slope is small. A kink nearer to the point than `step` is seen, a kink farther away is not.

Every element is checked, in all parameters, with 2 evaluations of the function each, and 2 more where the slopes first look bent. The checker zeroes all gradients before and after the check, restores each value exactly (but every poke counts as an edit, so a tape recorded over the set before `run` is stale after it: record the tape inside `f`), and returns a `GradReport` with `checked`, `kinks`, `failures` and, for the first failing element, `slot`, `index`, `analytic` and `numeric`. A report with `checked == 0` is `ok()`: assert the count when it matters.

## Arithmetic, reductions and matrix products

`t.add`, `t.sub`, `t.mul` and `t.div` (`ps, a, b`) broadcast both operands as `TensorView.add` and the others do ([operators](operators.md#semantics)). `t.sum`, `t.mean` and `t.max` (`ps, x, axes, keep`) reduce over any list of distinct axes. `t.matmul(ps, a, b)` multiplies the last two axes and broadcasts the batch axes. Each forward call runs the operator of `operators.blood` on views of its operands, so a parameter or an earlier node is read where it is and never cloned. Every shape, axis, rank and size error of the operator arrives as `TapeError.Tensor { error }` (`Broadcast`, `Axis`, `Permutation`, `Range`, `Rank`, `Length`, `Oversized`) before anything is pushed, and an unknown `Var` is `UnknownVar`. No public call traps on bad input. The former `TapeError.Shape` is gone: compatible shapes of different rank or with a length of 1 now broadcast.

**Backward rules.** `g` is the gradient of the node and `s` the stretched axes.

| Node | Rule |
| --- | --- |
| `add` | `a += unbroadcast(g)`, `b += unbroadcast(g)`. |
| `sub` | `a += unbroadcast(g)`, `b -= unbroadcast(g)`. |
| `mul` | `a += unbroadcast(g * b)`, `b += unbroadcast(g * a)`. |
| `div` | `a += unbroadcast(g / b)`, `b -= unbroadcast(((g / b) * a) / b)`. The denominator rule keeps ordinary FP32 rounding. With finite inputs and nonzero `b`, it can recompute a term in FP64 if the intermediate quotient or product overflows or underflows, then round once to FP32 before reducing broadcast axes. |
| `sum` | Every element of `x` receives the gradient of its group: `g` stretched over the reduced axes. |
| `mean` | The same, with `g` divided by the group size (as in the forward value, in FP32). |
| `max` | The gradient of a group is divided evenly between the elements equal to its maximum. |
| `matmul` | `a += unbroadcast(g * b^T)`, `b += unbroadcast(a^T * g)`, with the last two axes transposed as views. |

`unbroadcast(g)` for an operand is the sum of `g` over the axes its shape stretched (leading axes it lacks, and axes of length 1 against a longer one) and nothing else. It is the same operator `sum`, which accumulates in 64 bits. With no stretched axis `g` is added as it is. For a matmul it also sums the batch axes that one operand did not have, so a weight shared by a batch collects every batch.

**Values the rules fix.**

| Case | Result |
| --- | --- |
| Ties for the maximum | Each of the `k` tied elements receives `g/k`, as PyTorch `amax`. `0.0` and `-0.0` tie, `inf` ties with `inf`, `-inf` with `-inf`. The checker sees a tie as a kink: the share lies between the one-sided slopes 0 and 1. |
| NaN in a maximum | A group with a NaN has the value NaN (as in the forward pass). Its NaN elements are the tied maxima and share the gradient. The other elements get 0. |
| Empty reduced axis | `sum` and `mean` of nothing have no element in `x` to receive a gradient, so the gradient of `x` stays empty. The mean value is NaN. `max` of an empty axis is refused by the forward call with `Range` unless the result is empty too, when nothing is computed and nothing flows. |
| Division by zero | IEEE 754 in the value and both gradients, never a trap. `a/0` is `±inf`. `da = g/b` is `±inf`, and `db = -((g/b)*a)/b` is `±inf` or NaN (`0/0` gives NaN in the value, in `da` an infinity, in `db` NaN). A zero upstream gradient times an infinity is NaN. |
| Empty tensors | Each rule works on an empty operand or result and writes nothing. A broadcast of a length-1 axis to 0 sums nothing and gives 0. |
| Inner length 0 | The product is zeros of shape `[batch.., m, n]`. `da` has shape `[batch.., m, 0]` and `db` shape `[batch.., 0, n]`, both empty, so the gradients of both operands keep their shape and stay 0. |
| Rank 0 | Allowed for arithmetic, `sum`, `mean` and `max` (with no axis, a copy). A scalar against `[2,2]` collects all four elements. `matmul` needs rank 2 or more. |

**Guarantees of the tape.** Reachability and the stale-parameter check run over `Add`, `Sub`, `Mul`, `Div`, `Sum`, `Mean`, `Max` and `MatMul` parents as over any node, a bad seed is `SeedShape`, an unrecorded tape is `NotRecording` (also for `backward`, before its seed is allocated), and all of these are decided before the first gradient buffer exists (the tests count allocations). Nothing is written to the set until the end of the pass.

**Memory.**

| Cost | Amount |
| --- | --- |
| Per forward node | One tensor of the result (4 bytes per element) plus, when recording, one `TapeOp` (a few words, `Leaf` is the largest). No operand is copied, a stretched operand costs nothing, and an inference tape pushes no op. |
| Backward pass | One zeroed gradient per live node that needs one (the size of its value). A node needs a gradient when it is a parameter or has a parent that does, so an `input` and what is computed only from constants get no buffer and no rule: the first layer fed by data does not compute `g * W^T`. Interior gradients are released after use. |
| Temporaries of one rule | `add`, `sub`: none if no axis was stretched, otherwise the sum (the size of the operand). `mul`: none for equal shapes, otherwise one tensor of the result size. `div`: one or two of the result size. `sum`, `mean`: one of the size of `x`, which replaces its gradient, and one of the size of `g` for the mean. `max`: two of the size of `x` (the marks and their product) and two of the size of `g`. `matmul`: one of the product size per operand. All are freed when the rule ends, one rule at a time. |

Transposed operands of matmul take the paths of [the operator table](operators.md#which-layout-takes-which-path): `g * b^T` reads both operands along the inner axis. `a^T * g` reads `g` along its rows.

**Adding an operator.** 1. Add one variant to `TapeOp`. 2. Add it to the three `match` expressions of `backward_parts`: its parents are reachable, it needs a gradient when a parent does, and its rule takes the node's gradient with `tape_take` and adds into `grads[parent.at]` for each parent that needs one. The compiler refuses a variant that is missing from one of them. 3. Write the forward function and the rule in a new file. A `priv fn T.f` method is visible to its own file only, so such a file uses `tape_check`, `tape_operand` and `tape_push` and free `priv fn`s such as `tape_unbroadcast`, as `tape_views.blood` and `tape_ops.blood` do. 4. Test the rule alone against hand values and with `GradCheck`, and add a case to the tied-weights comparison when it takes part in a branch.

**Scatter.** `tape_scatter`, which every view gradient passes through, walks the storage position with the layout steps instead of calling the checked `Layout.position` per element. The test compares it bit for bit with the checked walk on permuted, sliced, broadcast, rank 0, empty and rank 8 layouts.

## Tests of the arithmetic nodes

`tape_ops_tests.blood` checks each rule against `GradCheck` (67 cases at the default tolerance, none loosened) and against hand values. The cases cover rectangular, odd (5 by 1 by 3, 5 by 7 times 7 by 3), broadcast on both sides, transposed, batched (one operand batched, both batched with different batch shapes), rank 0, length 1 and empty shapes, every reduction with and without `keep`, and ties. A two-layer net (matmul, bias by broadcast, mean) with one weight in both layers is compared with the same net with two weights, and its gradient is the sum of the two. Refusals are shown to push nothing, allocate nothing and leave gradients zero, also for stale parameters and wrong seeds through the new nodes. Each rule was mutated by hand (a dropped operand, a sign, a swapped operand, no division by the group or the tie count, no unbroadcast of length-1 axes, a wrong scatter step, a parent missing from reachability) and a test fails for each.

## Views and the checker: tests

`tape_views_tests.blood` checks every view rule against `GradCheck` and against hand-calculated gradients for rank 0, empty axes, length-1 axes and chains. It compares a graph with a tied weight (used as a transposed copy, a stretched row and directly) with the sum of its three paths run alone, refuses wrong seeds and stale parameters with no write and no allocation, shows that refused views leave the tape alone, and measures that an inference view allocates one output and no op. The checker is shown to pass a right gradient and to fail a gradient that drops a stretched copy, repeats one, or is off by 2%, to accept subgradients at a kink and refuse values outside, to hold curved functions (100*w^2, w^4) to the tolerance in every slot, to fail on NaN and to leave values and gradients as it found them.

## Layer nodes

`relu`, `gelu`, `layer_norm`, `embedding` and `cross_entropy` are nodes with their own backward rules, and `Linear`, `LayerNorm` and `Embedding` register named parameters. See [layers](layers.md).
