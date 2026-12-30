# CPU tensor operators

This API is new in 0.5.0. It builds on [CPU tensors](tensor.md) and is not used by the GPT library, the workers or any file format. The code is in [operators.blood](../operators.blood), the tests in `operators_tests.blood`.

```blood
let a = bloodtorch.Tensor.zeros([2,3,4])?
let b = bloodtorch.Tensor.zeros([4,5])?
let c = a.view().matmul(b.view())?              // shape [2,3,5]
let m = c.view().mean([2],true)?                // shape [2,3,1]
let d = c.view().sub(m.view())?                 // broadcast back to [2,3,5]
```

The allocating operators in this table read `TensorView` operands through their strides and return a new contiguous `Tensor`. They accept transposed, sliced and broadcast views and leave the inputs unchanged. Matrix multiplication can copy strided values into scratch space.

| Operator | Result |
| --- | --- |
| `a.add(b)`, `a.sub(b)`, `a.mul(b)`, `a.div(b)` | Elementwise, NumPy broadcasting of both operands. |
| `v.sum(axes, keep)`, `v.mean(axes, keep)`, `v.max(axes, keep)` | Reduction over `axes`. With `keep` the reduced axes stay with length 1, otherwise they are removed. |
| `a.matmul(b)` | Matrix product of the last two axes. Batch axes (all earlier ones) broadcast. |

## Writing into a result you own

| Operator | Result |
| --- | --- |
| `out.add_into(a, b)`, `out.sub_into(a, b)`, `out.mul_into(a, b)`, `out.div_into(a, b)` | The values of `a.add(b)` and so on, written into `out`. |
| `out.sum_into(v, axes, keep)`, `out.mean_into(v, axes, keep)`, `out.max_into(v, axes, keep)` | The values of `v.sum(axes, keep)` and so on, written into `out`. |

```blood
let out = bloodtorch.Tensor.zeros([4096,2048])?
for step in 0..100 { out.add_into(a.view(),b.view())? }   // no allocation after the first line
```

Each result is the bits of its allocating twin, and every element of `out` is overwritten, so its old contents do not matter. Timings suggest that a result above about 1 MiB lands on pages that are new to the process, so its first write takes about 0.6 microseconds per 4 KiB page, which was most of the time of `add` on 256 x 1024. A loop that calls an `_into` operator allocates nothing, so memory stays at `out` plus the operands, which is the bound. The allocating operators keep their signatures and results. There is no `matmul_into`. Tape operations also have no `_into` forms.

| Topic | Contract |
| --- | --- |
| Result shape | `out` must have exactly the shape the allocating operator would return, with `keep` applied. Otherwise `OutputShape { axis }`, where `axis` is the first axis whose length differs, or the smaller rank when only the rank differs. The same element count is not enough: `[3,2]` does not take a `[2,3]` result. |
| Order of errors | The errors of the allocating operator come first (`Broadcast`, `Oversized`, `Axis`, `Permutation`, `Range`), then `OutputShape`. Every error is returned before the first write, so a refusal leaves `out` unchanged, does not count as a write in `out.edits()` and allocates nothing. |
| Aliasing | The compiler rejects `out.add_into(out.view(), b)` with `call_aliases` before execution. A named view and a clone of the view still borrow `out`. Clone the tensor itself for independent storage. There is no runtime alias error. See the [compiler checks](../verify/tensor.ps1). |
| Empty result | A result with no elements is accepted and nothing is written. A sum or mean over an empty axis overwrites `out` with 0 or NaN, as the allocating form returns. |
| Reductions | A reduction result holds one element per group. It is small, so a fresh one costs no page faults. `sum_into`, `mean_into` and `max_into` exist so a loop allocates nothing, but they were not faster than the allocating forms on 256 x 1024 and 4096 x 2048. |

## Semantics

| Topic | Contract |
| --- | --- |
| Type promotion | None. Only FP32 can exist (`TensorSpec` refuses every other dtype and any CUDA device), so every operand and result is FP32 on the CPU. Mixed dtypes or devices cannot be built, so no operator has to refuse them. A future dtype must add its promotion rule here. |
| Broadcasting | Shapes align from the last axis. Two lengths are compatible when equal or when one is 1. 1 against 0 gives 0. A missing leading axis counts as 1. Incompatible: `Broadcast { axis }`, where `axis` counts from the left of the result. |
| Division by zero | IEEE 754. `x/0` is `±inf`, `0/0` is NaN. It never traps. The same holds for overflow to infinity and for NaN in any operator: `add`, `sub`, `mul`, `div`, `sum`, `mean` and `matmul` propagate them as IEEE arithmetic does. |
| Axes | `axes` is any list of distinct axes of the operand. Order does not matter. An axis not below the rank gives `Axis { axis, rank }`, a repeated axis `Permutation` (as for `permute`). An empty list reduces nothing and returns a copy (`sum`, `mean` and `max` equal the input, also -0.0 stays -0.0). To reduce everything, list every axis. A rank 0 operand accepts only the empty list. |
| Sum accumulation | Each element is added to a 64-bit float, and the result is rounded to FP32 once. This does not depend on the order of the axes, and a sum of more than 2^24 ones is exact where FP32 accumulation stalls at 16,777,216. A group of only -0.0 gives -0.0. Each result adds its elements one at a time in row-major order of the group, whichever walk runs, so the order never changes the bits. |
| Mean | The 64-bit sum divided by the count in 64 bits, rounded once. |
| Max | NaN wins: a group that holds a NaN gives NaN, wherever the NaN sits. `-inf` and `inf` order normally. When 0.0 and -0.0 tie for the largest value, the sign of the result is not specified. |
| Empty reduced axes | The group has no elements. `sum` is 0, `mean` is NaN (0/0, as NumPy). `max` is refused with `Range { axis, start: 0, end: 1, len: 0 }`, the first empty reduced axis, because it has no identity. When the result has no elements either (another kept axis is 0), no group exists and nothing is refused. |
| Matmul operands | Both need rank 2 or more, else `Rank { rank }` with the offending rank. Vectors are not promoted. Use `reshape` or `broadcast` to give them a matrix shape. The inner lengths must match: `Length { expected: k of a, actual: k of b }`. Batch axes broadcast like any shape, with the axis index counted in the batch part. |
| Matmul accumulation | FP32, in the order each path adds (below). The 8-lane path keeps 8 partial sums, then adds the tail one element at a time. Its first-order error estimate is `(k/8+4+k mod 8)·2^-24 · Σ\|a·b\|` for 8 lanes, 3 levels of horizontal adds and 0 to 7 tail elements. The sequential paths have `(k+1)·2^-24 · Σ\|a·b\|`. These estimates assume no overflow or underflow. Different layouts can produce different results, including nonfinite values when intermediate sums overflow. |
| Empty matmul | A zero in a batch, row or column axis gives an empty result. An inner length of 0 is a sum of nothing: a result of zeros with the full shape `[batch…, m, n]`. |
| Size | The result is checked like any tensor: more than 4 GiB is `Oversized`, also when both operands are small, and more than 8 axes cannot occur because operands have at most 8. |

## Errors and allocation

Every shape error is a `TensorError` returned before the result is allocated, so a refusal allocates and writes nothing (the tests count `std.perf.heap_allocs`, with a successful call of the same shape as positive control). No operator traps on a valid view: all products of lengths are checked by the tensor size limit before they are used. Errors, in the order checked:

| Operator | Errors |
| --- | --- |
| `add`, `sub`, `mul`, `div` | `Broadcast`, `Oversized` |
| `sum`, `mean`, `max` | `Axis`, `Permutation`, `Range` (`max` over an empty axis) |
| The `_into` forms | The errors of the operator, then `OutputShape` |
| `matmul` | `Rank`, `Length`, `Broadcast`, `Oversized` |

A request that is valid but larger than the free memory is not a `TensorError`, as for `Tensor.zeros`.

## Copies and temporary memory

Matrix products share one packed copy of the right operand when needed.
For each distinct batch matrix it contains `k·n` floats, or just `n`
when the inner stride is zero. Repeated batch axes also take one slot
along that axis. A broadcast column needs no packed copy. For example,
an `[8,1,1]` tensor broadcast to `[8,128,256]` can be multiplied directly.
The packed copy is bounded by the source storage size, independent of worker count.
Packing several distinct matrices together can require more temporary
space than processing a batch one matrix at a time. An ordinary row-major
right operand needs no copy. The caller-supplied forms reuse the supplied tensor.

With at least two workers and 524,288 or more output elements, the four
parallel arithmetic operators reserve the result without zeroing it.
Workers compute disjoint ranges in a reusable 262,144-element FP32 block
(1 MiB of scratch per call). After each join the caller appends the
completed values in order, including a partial last block. This uses two
allocations. It avoids a full-result zero fill but still copies each
block and leaves the first write to the final storage on the caller.
Smaller outputs and calls with zero or one worker retain the original
allocation path. Shape and size checks precede both allocations.

## Which layout takes which path

The vector kernels use eight FP32 lanes and unaligned loads. `kernels.dot` and `kernels.add_scaled` process only multiples of 8, so the operator adds the last 0 to 7 elements itself. Existing kernels are not changed.

| Operator | Vector path | Scalar path |
| --- | --- | --- |
| Elementwise | Each operand has stride 1 or 0 on the last axis, after broadcasting. That includes contiguous tensors, row slices, a repeated row such as `[m,n] + [n]` and a repeated column such as `[m,n] - [m,1]`. Blocks of 8, then the scalar tail. | Any other last-axis stride, such as a transposed operand. Each element is read at `start + k·stride`. The start of a row is computed once per row, not per element. |
| Reductions | `max` along a last reduced axis with stride 1. For `sum` and `mean` no lane is written by hand: the 64-bit adds of one result form a chain, so independent results are added side by side. When the last kept axis steps less than the last reduced one, as in `[N,D].sum([0])`, up to 64 neighbouring results accumulate together in a fixed stack buffer, so storage is read in order. When one result is one run along a contiguous last axis, as in `[N,D].sum([1])`, four runs are added side by side. | A loop over every element. Both walks of `sum` and `mean` add the elements of a group in the same order and give the same bits. |
| Matmul | A 4×16 tile holds eight vectors of output across up to 128 inner positions. Rows and columns left over use the four-term loop and `add_scaled`. When both inputs have unit inner stride, a 2×4 tile computes eight dots at once. Each dot uses the original eight lanes, horizontal sum and tail. | Up to seven trailing columns on the row path or seven inner terms on the dot path. |

Slicing a contiguous row keeps unit column stride. The right operand
needs packing only if it has multiple columns, its column stride is
greater than one and the two inputs lack a common unit stride along the
inner axis. Dot products read repeated columns directly. On the row path,
a repeated column is computed once for the complete vectors and separately
for the scalar tail to preserve their different rounding. A single
strided column stays on its original path even if packing would change
its stride. The [tests](../operators_tests.blood) check the 1e-6
absolute-term bound on deterministic fractional inputs with inner lengths
64, 127, 128, 129 and 257. Another check adds a leading one and 63 terms
of 2^-24. It distinguishes dot accumulation from one sequential sum.
The multiple-of-1/4 fixtures remain exact. A worker split never selects
a different accumulation order.

## Multithreaded variants

Each operator has a variant with an explicit worker count, declared `needs { std.tasks.Tasks }` and `fails { TensorError }`. The caller provides the scheduler, as for `parallel_gradient`. The existing operators are unchanged and need no scheduler.

| Single thread | Multithreaded |
| --- | --- |
| `a.add(b)`, `sub`, `mul`, `div` | `a.add_parallel(b, workers)`, `sub_parallel`, `mul_parallel`, `div_parallel` |
| `v.sum(axes, keep)`, `mean`, `max` | `v.sum_parallel(axes, keep, workers)`, `mean_parallel`, `max_parallel` |
| `a.matmul(b)` | `a.matmul_parallel(b, workers)` |

| Topic | Contract |
| --- | --- |
| Result | The same bits as the single-thread operator, for every worker count and every layout. The results are divided over workers: a range of flat positions for elementwise operators, a range of results for reductions, a range of whole rows (counted over all batches) for matmul. Each result is computed by the same code in the same order as on one thread, so nothing is summed in a different order. |
| Errors | Identical to the single-thread operator, in the same order, before the result is allocated. |
| `workers` | Requested chunks per dispatch, subject to chunk alignment and the number of results. Large arithmetic results use one dispatch per block. The scheduler limits how many run at once. Values 0 and 1 run on one thread. Every larger value up to the largest `u64` is accepted. |
| Threshold | Arithmetic uses 65,536 output elements. Reductions use 65,536 input elements. Matrix multiplication uses 262,144 multiply-adds across all batches. A smaller call takes the single-thread path. The [release measurements](#dispatch-thresholds) report where the parallel variant was slower. |
| Limits | Even above the cutoff, a reduction stays on one thread if the outputs fit in one aligned chunk. The column path aligns chunks to 64 outputs and the other path to four. For example, reducing a contiguous `[4096,32]` over axis 0 has just one chunk, while `[4096,65]` can split. A matmul is divided by rows, so one row runs on one thread. When needed, all chunks read the same [packed right operand](#copies-and-temporary-memory). |
| Allocation | The caller reserves large arithmetic results and appends [computed blocks](#copies-and-temporary-memory). Smaller calls still zero the output before starting workers. In the [earlier version 2 runs](../benchmarks/pytorch-comparison-87-90/README.md), even the large result was zero-filled first. |
| Autograd | `GradTape` calls the single-thread operators. `GptTape.parallel_backward` splits a batch by rows instead, which gives other bits than one tape. See [threads](composable-gpt.md#threads). |

## Verification

### Large matrix profile

The [#91 profile](../benchmarks/matmul-91/README.md) records all layouts
before and after blocking, including the initial rounding regression.

Run `pwsh -NoProfile -File verify/operator-profile.ps1 -Suite matmul` alone.
This release-build diagnostic times 512×1024 by 1024×512 products in all
four storage layouts. Each input is filled with multiples of 1/4 in
−2 through 2. Each layout and worker count must match the full
scalar reference product exactly before timing. Each of seven windows alternates which
method starts first. Time two single-thread calls or five eight-worker
calls per window, including result allocation and release. Keep both
warmup windows in the record. Report the median of the last five windows.

Separately time ten calls per window to zero the result or allocate and
gather one transposed right operand. These are isolated costs and need
not add up to the end-to-end time. Report effective input and output
bandwidth as the two input sizes plus the result size divided by time
(5 MiB per call). This measures useful bytes per second, independent of
repeated reads or physical cache traffic. Preserve input hashes, allocation
counts and all windows. The [PyTorch comparison](pytorch-comparison.md)
supplies the cross-library results.

### Elementwise profile

The [#92 profile](../benchmarks/elementwise-92/README.md) records the
allocation and first-write probes, including slower trials.

Run `pwsh -NoProfile -File verify/operator-profile.ps1 -Suite elementwise`
alone. Time a contiguous FP32 add with eight workers on 256×1024 and
4096×2048, respectively 50 and five calls per window. Use two warmups
and the median of five further windows in a release build. Require all
results to match the ordinary addition before reporting.

Measure reserving storage, writing the first and second time in 4 KiB
blocks, creating and releasing a zero tensor, computing into existing
storage with the original chunked loop, and the full allocating parallel
call. Estimate the first-write premium by subtracting the repeat write
from the first. The separate probes isolate costs but do not partition
the full call exactly. Reserving capacity uses a different entry point
from filling a vector. The `reserve` heap counts cover all three reserve and write phases together.
The two write rows use zero placeholders for those counters. The repeat
interval also includes one read and sink addition after the first write.
Neither measurement determines OS allocator policy.

### Dispatch thresholds

Run `pwsh -NoProfile -File verify/operator-profile.ps1 -Suite thresholds`
alone in a normal release build. Use the public operators and eight requested
workers with the production thresholds. Compare to ordinary operators.
Test work sizes from 32,768 to 1,048,576 in powers of two. Arithmetic
and reductions use 512 columns. Time all four arithmetic operations, row
sum, mean and max, and column sum. Matrix products use 32 inner terms
and 32 output columns. Work units are as in the threshold table.

Check all bits before timing. Alternate which variant starts first and
run 4,194,304 work units per window. Keep the two warmups and use the
median of five samples. For each family consider the current floor of
65,536 and larger sizes. Pick the first size where every measured member
is faster in the parallel variant both there and at the next size.
If none qualifies, retain the current floor and report the uncertainty.
The smaller control exercises the fallback and cannot show whether a
lower cutoff would win.

In the [Ryzen 7 5700X measurements](../benchmarks/thresholds-100/README.md)
the first qualifying matrix size was 262,144
multiply-adds. All measured reductions qualified at 65,536 elements.
Arithmetic did not qualify at any pair and retains its floor. In
particular at 65,536 elements the four operations took 1.47 to 1.62
times the single-thread median. These cutoffs are dispatch choices,
not guarantees that each call benefits.

### Correctness tests

```powershell
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File verify/tensor.ps1
.tools\bin\blood.exe test -k operators      # after the session setup in stack.md
```

`operators_tests.blood` compares every operator with a scalar reference written over `TensorView.at`. Tolerances are stated at the top of that file: elementwise results and all results on the exact fixtures (multiples of 1/4) must be bit equal. The `ot_fill_inexact` fixtures use 1e-6 times the sum of the absolute terms, an empirical test limit on these particular inputs. The general FP32 error bound grows with the inner length. The tests of the multithreaded variants compare the bits with the single-thread operator for 0, 1, 2, 3, 8 and 64 workers, on shapes above and below the threshold, odd and rank 3 shapes, broadcast, transposed and sliced views, batched matmul, empty results and every refusal. The tests cover rectangular and odd sizes (1, 7, 8, 9, 15, 17, 33), broadcast, transposed and sliced inputs, rank 0 and rank 8, zero lengths and every refusal.

`verify/operators-benchmark.ps1` times each operator against a plain scalar loop on the same fixture and writes raw windows to a new folder in `runs/`. It refuses to run beside another `bloodtorch` process. `std.perf.heap_bytes` only counts up, so the allocation figures are bytes requested by one call, not a live peak. It is not part of CI. [Recorded results](../benchmarks/operators/README.md) state what is faster and what is not.
