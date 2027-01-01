# Operator and dtype compatibility matrix

This page is new in 0.5.0 (issue 35). It lists every public operation of the v0.5 tensor API with the dtypes it accepts on the CPU, what the CUDA path does with it, the numerical limit that is fixed for it and the typed error for each case it refuses. Every cell comes from the code, the tests or a check named in the cell. Where nothing covers a claim, the cell says so.

Reproduce the rows that run on the CPU with [`verify/compatibility.ps1`](../verify/compatibility.ps1). CI runs it. The CUDA column is checked only by [`verify/cuda-tensors.ps1`](../verify/cuda-tensors.ps1), which needs a GPU and is not part of CI either. Performance is in [Performance against the baselines](#performance-against-the-baselines).

## How to read it

- **CPU** names the dtypes and the tests that cover the row. `build.ps1` runs every `*_tests.blood` file listed here. Files in `verify/` are named when they cover the row from another package.
- **CUDA** says what the CUDA build does. "No call" means that no function of that name exists on the device, so the operation cannot be requested. Nothing falls back to the CPU.
- **Limit** is the tolerance or the claim of bit equality, and where it is fixed.
- **Refused** gives the typed error. Errors are written as the text that `Show` prints, with an enum prefix left out in some cells for width. `(V)` marks a refusal that [`verify/compatibility.ps1`](../verify/compatibility.ps1) asserts as exact text on every run.
- The enums grow. End a `catch` with a general arm.

### v0.6.0 API changes for the v1 review

The [caller-supplied output operators](operators.md#writing-into-a-result-you-own)
use the destination as the mutable receiver, as in `out.add_into(a, b)`.
The new `TensorError.OutputShape { axis }` variant can break an exhaustive
match written against 0.5.0. Handle it explicitly or include a general arm.
The compiler rejects an input view of the destination with `call_aliases`.
The [API freeze](https://github.com/tribaxat/blood-torch/issues/72) still
needs to consider naming and whether to add `matmul_into`. Neither matrix
multiplication nor the tape currently offers an `_into` form.

## Dtypes and devices

`DType` names four types. Only F32 can be allocated, on the CPU and on the device. Every operator takes F32 operands, so no operator has a promotion rule and no operator refuses a mixed pair: a mixed pair cannot be built.

| Dtype | Bytes | CPU tensor | CUDA tensor | Error |
| --- | --- | --- | --- | --- |
| F32 | 4 | Supported. `Tensor.zeros`, `allocate`, `from_vec`. | Supported by `CudaTensor.upload` and `zeros`, on device index 0 only in the checks. | |
| BF16 | 2 | Refused. | Refused by `CudaTensor.zeros`. | `TensorError.UnsupportedDType { dtype: DType.BF16 }` (V). CUDA case "BF16 allocation" of `cuda-tensors.ps1`. |
| F16 | 2 | Refused. | Refused by `CudaTensor.zeros`, same code as BF16. Not a separate case of the check. | `TensorError.UnsupportedDType { dtype: DType.F16 }` (V) |
| I64 | 8 | Refused. | Refused by `CudaTensor.zeros`, same code as BF16. Not a separate case of the check. | `TensorError.UnsupportedDType { dtype: DType.I64 }` (V) |

| Request | Error |
| --- | --- |
| A CUDA device from the root package, `TensorSpec { device: .Cuda { index } }` or `Tensor.to(.Cuda { index })`, also on a machine with a GPU | `TensorError.UnavailableDevice { device: TensorDevice.Cuda { index: 0 } }` (V). The root links no accelerator. |
| A dtype other than F32 and a CUDA device together | `UnsupportedDType`. The dtype is checked first (V). |
| A CUDA tensor handed to a context that did not make it | `CudaError.ForeignTensor`. CUDA check, no CPU equivalent. |
| A device that does not exist | `CudaError.NoDevice { index, status }` from `CudaContext.open`. CUDA check covers `open(1)` and `open(2^32)`. |

Integer inputs of the tape (class labels, embedding ids) are `[u64]` slices, not tensors of dtype I64. A value not below the class or row count is `TapeError.BadIndex { at, value }`.

The GPT trainer has its own opt-in BF16 and FP16 projection paths with FP32 storage. They are not part of the tensor API and are documented in [precision](precision.md).

## Tensors and views

All on the CPU, F32, covered by [`tensor_tests.blood`](../tensor_tests.blood) and [`views_tests.blood`](../views_tests.blood), and by [`verify/tensor.ps1`](../verify/tensor.ps1) for the rejections that the compiler makes. CUDA: no tensor of the root package lives on the device. `CudaTensor.upload(view)` copies the storage behind a view and keeps its layout, `download` returns host storage. Covered by `cuda-tensors.ps1`.

| Operation | Limit | Refused |
| --- | --- | --- |
| `Tensor.zeros`, `allocate`, `from_vec`, rank 0 to 8, zero axes | None: no arithmetic. | `Rank { rank: 9 }` (V), `Oversized` for more than 4 GiB, also beside a zero axis (V), `Length { expected, actual }` for the data (V), `UnsupportedDType`, `UnavailableDevice` (above). |
| `clone`, `to(.Cpu)` | A bit-exact independent copy. | `to` of a CUDA device: `UnavailableDevice` (V). |
| `values`, `values_mut`, `at`, `set` | None. | A wrong index length or an index out of range stops the program with exit code 101 (`verify/tensor.ps1`). It is not a typed error. |
| `reshape` of a view | None, a view. | `Reshape { from, to }` (V), `NotContiguous` (V) for a noncontiguous view. |
| `permute`, `transpose` | None, a view. | `Permutation` (V), `Axis { axis, rank }` (V). |
| `slice` | None, a view. | `Axis`, `Range { axis, start, end, len }` (V). |
| `broadcast` | None, a view. | `Broadcast { axis }` (V), `Rank { rank }` for more than 8 axes (V), `Oversized`. |
| `view_mut` and its views | None. | `Overlap` for a writable broadcast that would stretch an axis (V). A write through a read-only view does not compile. |
| `to_tensor` | A bit-exact copy in row-major order. | `Oversized`, as for `zeros`. |

## Elementwise operators, reductions and matrix products

CPU: F32, [`operators_tests.blood`](../operators_tests.blood), also through [`verify/tensor.ps1`](../verify/tensor.ps1). Semantics are in [operators](operators.md). CUDA rows: `CudaTensor.binary`, `reduce`, `matmul`, case names from `cuda-tensors.ps1`.

| Operation | CUDA | Limit | Refused |
| --- | --- | --- | --- |
| `add`, `mul` | Supported, any rank up to 8, any strides. Check cases of add and multiply. | Bit equal to the CPU on the device, NaNs counted equal (`docs/cuda-tensors.md`, Tolerances). On the CPU one IEEE operation, bit equal to the reference (`operators_tests.blood`). | `Broadcast { axis }` (V). |
| `sub`, `div` | Refused: `CudaError.Unsupported { op: Sub }`, `{ op: Div }`. CUDA cases "binary CudaOp.Sub" and "Div". | CPU: IEEE 754. `x/0` is `+-inf`, `0/0` is NaN, no trap (V). | `Broadcast { axis }` (V for `div`). |
| `sum` | Supported over any axes and layout. | CPU: each element added to a 64-bit float, rounded once. 16,777,218 ones sum exactly (V). CUDA: FP64 per thread and a fixed tree, within `2*n*2^-53*sum(\|x\|) + 2^-23*\|cpu\|`, not bit equal to the CPU. | `Axis { axis, rank }` (V), `Permutation` for a repeated axis (V). A sum of an empty axis is +0.0 in every element (V, the value and its sign are asserted). |
| `mean` | Refused: `CudaError.Unsupported { op: Mean }`. | CPU: the 64-bit sum divided by the count in 64 bits, rounded once. An empty group gives NaN. | As `sum`. |
| `max` | Refused: `CudaError.Unsupported { op: Max }`. | CPU: exact. A NaN in a group gives NaN. | As `sum`, and `Range { axis: 0, start: 0, end: 1, len: 0 }` for an empty reduced axis (V). |
| `matmul` | Supported for rank 2, FP32, cuBLAS `Sgemm`, on plain or transposed operands, which includes slices. | CPU: FP32 with finite intermediate values, about `(k/8+4+k mod 8)*2^-24*sum(\|a*b\|)` on the 8-lane path and `(k+1)*2^-24*sum(\|a*b\|)` on sequential paths, bit equal on fixtures of multiples of 1/4, 1e-6 on `ot_fill_inexact` fixtures (top of `operators_tests.blood`). CUDA: within twice `k*u/(1-k*u)*sum(\|a\|*\|b\|)`, `u = 2^-24`. | `Rank { rank }` for an operand below rank 2 (V), `Length { expected, actual }` for the inner length (V), `Broadcast { axis }` for batch axes (V), `Oversized`. CUDA only: `CudaError.UnsupportedLayout { op: Matmul }` for rank above 2 (the CPU accepts batches) or for an operand that is neither plain nor transposed, such as a stride-0 broadcast. |

The allocating operators each allocate one result. Large parallel arithmetic calls also reuse one [1 MiB scratch block](operators.md#copies-and-temporary-memory) per call. For some layouts `matmul` also [packs the right operand](operators.md#copies-and-temporary-memory) once, shared by all row chunks. Blocked `nt` products retain the eight-lane accumulation order. Shape errors precede allocation (`operators_tests.blood`, "an operator allocates its result and nothing else", "matmul allocates scratch only for a layout that needs it").

## Tape operations

CPU: the tape holds F32 tensors. A parameter is a leaf that reads the `ParamSet`. Gradients are checked against central differences with the `GradCheck` defaults (step 0.01, `abs_tol` 0.001, `rel_tol` 0.005, [autograd](autograd.md#checking-a-gradient)) and against hand values. Backward rules are covered by [`tape_ops_tests.blood`](../tape_ops_tests.blood) (arithmetic, reductions, matmul), [`tape_views_tests.blood`](../tape_views_tests.blood) (views and the checker), [`layers_tests.blood`](../layers_tests.blood) (layer nodes) and [`gpt_tape_tests.blood`](../gpt_tape_tests.blood) (softmax, rotary). Every refusal of a forward call happens before anything is pushed. Every refusal of `backward` happens before a gradient buffer exists and leaves every gradient as it was.

CUDA: `CudaTape` has calls for `param`, `input`, `binary` (Add, Mul), `reduce` (Sum), `matmul` (rank 2), `backward`, `backward_with`, `download`, `clear`. A row below with "no call" has none of these, on any device. The CUDA check compares 25 graphs with the CPU tape. Its tolerance is `2*gamma*A + 2^-23*|cpu|` per element, `gamma = L*u/(1-L*u)`, `u = 2^-24`, `A` the sum of the absolute terms, and a second backward must give exactly twice the first gradient.

| Operation | CUDA | Limit | Refused |
| --- | --- | --- | --- |
| `input`, `param` | Supported (`CudaTape.input`, `param`). | None. | Stale parameters below. |
| `add`, `sub`, `mul`, `div` | `add` and `mul` supported. `sub` and `div`: `CudaError.Unsupported { op }`. | Gradients: `GradCheck` defaults and hand values, exact on multiples of 1/4. `div` keeps IEEE values and gradients, never traps. | `TapeError.Tensor { error: TensorError.Broadcast { axis } }`. |
| `sum` | Supported. | As above. | `TapeError.Tensor { error: Axis }`, `Permutation`. |
| `mean`, `max` | `CudaError.Unsupported { op }`. | As above. A tie shares the gradient evenly (`g/k`). | `TapeError.Tensor { error: Range { axis: 0, start: 0, end: 1, len: 0 } }` for an empty reduced axis (V). |
| `matmul` | Supported, rank 2. Batched: `CudaError.UnsupportedLayout { op: Matmul }`. | As above. | `TapeError.Tensor { error: TensorError.Length { expected: 3, actual: 2 } }` for an inner mismatch (V), `Rank`. |
| `reshape`, `permute`, `transpose`, `slice`, `broadcast` (view nodes) | No call. Give a view to `input` or `param`. | Exact: a view node copies elements and its gradient adds them back by position. Covered by `GradCheck` and hand values in `tape_views_tests.blood`. | `TapeError.Tensor { error: TensorError.Reshape { from: 6, to: 4 } }` (V), `Range`, `Permutation`, `Axis`, `Broadcast`, `Rank`, `Oversized`. A view node does not refuse a noncontiguous reshape: it materializes. |
| `relu` | No call. | Exact. The gradient at 0 is 0. | `UnknownVar` (V). |
| `gelu` | No call. | The exact erf form. Hand values 1e-5, equal to `GPT`'s gelu to 1e-6 over [-8, 8] (`layers_tests.blood`). | `UnknownVar`. |
| `layer_norm` | No call. | `eps = 1e-5`, f64 statistics. 1e-5 against the f64 reference, hand gradients 1e-6 relative (`layers_tests.blood`). | `Tensor { Length { expected, actual } }` for a `gamma` or `beta` of the wrong length (V), `Tensor { Rank { rank } }`. |
| `embedding` | No call. | Exact gather. A repeated id sums its gradient. | `BadIndex { at, value }` (V), `Tensor { Rank }` for a table that is not a matrix. |
| `cross_entropy` | No call. | 1e-6 + 1e-6*\|loss\| against the f64 reference, gradients 1e-6. Stable at logits of 1e4. | `BadIndex { at, value }` (V), `Tensor { Length { expected: 4, actual: 3 } }` for the label count (V), `Tensor { Length { expected: 1, actual: 0 } }` for no rows or no classes. |
| `softmax` | No call. | Hand values 1e-6. A `-inf` entry is exactly 0 (V). The composed GPT no longer calls it (its attention is one fused node), and the bounds of the next section hold for the whole model (`gpt_tape_tests.blood`). | `Tensor { Rank { rank: 0 } }` for a scalar (V), `Tensor { Length { expected: 1, actual: 0 } }` for an empty last axis. |
| `rotary` | No call. | Hand values 1e-6, norm preserving, the inverse rotation as backward (`gpt_tape_tests.blood`). | `Tensor { Length { expected: head, actual: channels } }` for a `head` that is zero or does not divide the channels (V), `Tensor { Rank }` for fewer than two axes. |
| `custom` | `CudaTape.custom` has no kernel: `TapeError.Unsupported { device: DeviceKind.Cuda }` when the declaration lacks CUDA, otherwise `CudaError.Unsupported { op: Custom }`. CUDA case "a custom operator is refused". | The library does not check that the rule is the derivative of the forward function. `GradCheck` on the points given. | `CustomCount { want, got }`, `CustomShape { input }`, `Unsupported { device: DeviceKind.Cpu }` for a declaration without the CPU (V), `GradTape.require(.Cuda)` on a CPU-only node: `Unsupported { device: DeviceKind.Cuda }` (V). Tests: [`tape_custom_tests.blood`](../tape_custom_tests.blood), [`verify/custom-layer.ps1`](../verify/custom-layer.ps1). |
| `backward_parts`, `ParamSet.add_parts` | No call. | The parts of one pass, added in order, give the bits of `backward_with` (`tape_tests.blood`). | Those of `backward_with`. `add_parts`: `UnknownParam`, `Stale { param }` for another shape or an edited value, before any part is added (`tape_tests.blood`). |
| `backward`, `backward_with` | Supported for the subset above. | Repeated backward adds, never clears. | `NotRecording` (V), `NonScalarRoot { len }` (V), `SeedShape`, `UnknownVar`, `UnknownParam`, `Stale { param }` (V). The CUDA tape adds `CudaError.ForeignTensor`. |

Inference tapes (`GradTape.new(false)`) record nothing and compute the same bits as a recording tape (`layers_tests.blood`). There is no inference mode on `CudaTape`.

## Layers, composed GPT and checks

CPU only, F32. CUDA: no layer, no `GptTape` and no optimizer runs on the device. The CUDA tape covers the linear model of the check, five training steps with the host optimizer step, and nothing beyond it (`docs/cuda-tensors.md`, Evidence).

| Operation | Limit | Refused |
| --- | --- | --- |
| `Linear`, `LayerNorm`, `Embedding` constructors and `forward` | Initial values within the documented bounds (`layers_tests.blood`). | `ParamError.DuplicateName { id }` (V), `TapeError.Tensor { error: Rank { rank: 1 } }` for a rank 1 input of `Linear` (V), `Length` for another width (V). |
| `GptTape.parallel_backward` | Groups 0 and 1 give the bits of `loss` and `backward`. More groups give the same bits under `Tasks.Deterministic` and `PoolTasks`, within an absolute 1e-5 of one tape for the loss and every gradient element (`gpt_tape_tests.blood`). | The refusal of `loss` and `backward` on one tape, with its position in the whole batch, and no gradient added (`gpt_tape_tests.blood`). |
| `GptTape.new`, `forward`, `loss`, `values_flat`, `flat` | Against the specialized trainer: logits 2e-5, loss 1e-5, every gradient 1e-4 of the largest of its parameter, moments 1e-4 and 2e-4, weights after an update `0.05*rate`. Tied head. Bounds are fixed at the top of [`gpt_tape_tests.blood`](../gpt_tape_tests.blood). | `GptTapeError.Config` for memory, absolute positions, another epsilon or a size `GPT.shape_error` refuses (V), `GptTapeError.Length { expected, actual }` (V). |
| `Gpt2Tape.new`, `with_positions`, `forward`, `loss`, `gpt2_backward`, `gpt2_step` | Against the frozen CPU forward: logits 2e-5, loss 1e-5 on a tiny model (`gpt2_tape_tests.blood`). At GPT-2 small size the same bounds hold on GPT-2-scale weights, also with nonzero biases and gains, in `verify/gpt2_tape.ps1` (outside CI): 6.7e-6 on the logits. A perturbed stress fixture is checked against a float64 forward with a bound derived from FP32 epsilon and the stream size, not against 2e-5, see the [guide](gpt2-tape.md#tolerances) and the [record](../benchmarks/gpt2-tape-141/README.md). Adapter gradients under `GradCheck` defaults. No model value has a gradient. CPU only. [Frozen GPT-2](gpt2-tape.md). | `Gpt2TapeError.Config` for another shape (V), `Length`, `Positions`, `NoTrainable` (V), `TapeError` `Length` for a time past the table and `BadIndex` (V). |
| `lora_init`, `lora_step`, `lora_eval`, `Gpt2Tape.forward_lora`, `loss_lora`, `lora_merge`, `lora_btp1`, `lora_save`, `lora_checkpoint`, `lora_load` | Merged weights against the adapter forward: logits 2e-5 on a tiny model (`lora_tests.blood`; at GPT-2 small the difference is 7.4e-4, see the [guide](lora.md#verifyloraps1)). Adapter gradients 1e-4 of the largest against a dense gradient, and `GradCheck` defaults. The frozen base hash is unchanged by every operation, and unloading gives the original predictions bit for bit. CPU only. [LoRA adapters](lora.md). | `LoraError.Spec` for a spec or seed that does not fit (V), `Base`, `Tokenizer`, `Malformed { at }`, `Mismatch` for a file (V), `TapeError.UnknownParam` for a set that is not the spec (V). |
| `GradCheck.run` | Defaults above. A small relu and matmul model passes with 6 elements checked and none failed (V). A report with `checked == 0` is `ok()`. | A NaN from the function fails every element (`tape_views_tests.blood`). |
| `ParamSet.register`, `find`, `ids`, `name` | Exact. | `ParamError.EmptyName` (V), `ReservedName` for a `#` prefix (V), `NameTooLong { len }` above 128 bytes (V), `DuplicateName { id }` (V), `UnknownParam`. |
| `ParamSet.save`, `load` (`BTPS` version 1) | Bit exact round trip, also for -0.0 and subnormals (`params_tests.blood`). 38 bytes for one entry named `w` of 3 values (V). | `ParamBytesError.Malformed { at }` for a damaged or short file (V), `Mismatch` for another name, shape or count (V), `NonFinite` on save (V). A refused load changes no value and no edit count. |
| `ParamSet.load_from` | Bit exact. | `LoadError.Count`, `Name`, `Shape`. |
| `Optimizer` `Sgd`, `Adamw`, `Schedule`, `freeze` | SGD: hand values, exact where the numbers are exact, else 1e-5. AdamW: bit equal to `AdamW.apply` over the joined vector (`optimizers_tests.blood`). | `OptimError.BadConfig` for a negative rate (V), `NonFinite` for a NaN gradient with the values unchanged (V), `Mismatch`, `UnknownParam`. |
| `Optimizer.save`, `load` (`BTOP` version 1) | A restored optimizer makes the next update bit for bit ([`verify/optimizers.ps1`](../verify/optimizers.ps1) across two processes). | `OptimError.Malformed { at }`, `Mismatch`. |
| Classifier from another package | Held-out accuracy at least 0.90 on all five declared seeds, reloaded logits bit equal ([classifier](classifier.md), [`verify/classifier.ps1`](../verify/classifier.ps1)). | `ParamBytesError.Malformed` and `Mismatch` for damaged files. |

## What the CPU check asserts

[`verify/compatibility.ps1`](../verify/compatibility.ps1) builds a package outside the library with public functions only, Python off the path, in a new folder in `runs/`. At writing it asserts 73 rows in about 2 s after the build and the script stops below 70. A changed refusal fails with the row name, the text it got and the text it wanted. Its program is [`verify/compatibility.blood.txt`](../verify/compatibility.blood.txt). It does not time anything, and it does not check the CUDA column.

## Evidence for this revision

The table below is the historical record from [the original matrix](https://github.com/tribaxat/blood-torch/commit/830dad275c3c72d57bdd66022dd455140eb65cb5)
based on `8f945a8`. The [current CUDA check](cuda-tensors.md#check)
covers 228 cases including four additional graph variants with leading
singleton dimensions. The [coverage map](test-coverage.md) describes the
later regression tests.

| Check | Result |
| --- | --- |
| `build.ps1` | 183 tests passed, none failed, CLI and examples built. |
| `verify/tensor.ps1` | Passed. |
| `verify/compatibility.ps1` | 73 rows hold. |
| `verify/cuda-tensors.ps1` | 180 cases, 0 failed, no byte left at close, run alone on an idle GPU: RTX 3090, compute capability 8.6, driver 621.14. The extension guide added one case, a custom operator refused on the device. |

CI has no GPU, so no CUDA claim above is checked in CI.

## Performance against PyTorch on the development branch

[Two protocol v3 runs at d5e579f](../benchmarks/pytorch-comparison-91-101/README.md) agreed on all 152 verdicts. Of the 96 rows shared with v0.5.0, BloodTorch was faster on 11, equal on 3 and slower on 82. All 24 parallel CPU operators were slower. Of 32 caller-allocated rows, one was faster and one equal. Only BloodTorch allocated those outputs outside the timed window.

The large CUDA linear model took 0.587 ms for forward in each run and 0.880 and 0.925 ms for backward. The small backward beat PyTorch in both runs, with [substantial variation in run 2](../benchmarks/pytorch-comparison-91-101/run-2/report.csv). The [v2 comparison](../benchmarks/pytorch-comparison-87-90/README.md) and the earlier CPU tape timings below describe different revisions.

## Performance against the baselines

Every number below is copied from a file under `benchmarks/` and was not measured again for this page. Each is an estimate from one run on one machine (Ryzen 7 5700X, Windows 11, Blood 0.0.25, one thread for the CPU cases) and says so in its own report. The ratios are those the reports give.

### Composed GPT against the specialized CPU trainer

Median of 5 sample windows after 2 warm-up windows, from [benchmarks/composable-gpt](../benchmarks/composable-gpt/README.md) ([`windows.csv`](../benchmarks/composable-gpt/windows.csv)), revision `04adfb4`, one update, FP32. The loss difference was 0 and the largest gradient difference below 2e-6 of the largest gradient in every case ([`checks.csv`](../benchmarks/composable-gpt/checks.csv)).

| Case | Specialized, ms | Composed, ms | Composed / specialized |
| --- | --- | --- | --- |
| 1 layer, width 32, 8 rows, context 32 | 3.374 | 4.732 | 1.40 |
| 2 layers, width 64, 16 rows, context 128 | 132.5 | 189.2 | 1.43 |
| 2 layers, width 64, 4 rows, context 512 | 185.7 | 296.7 | 1.60 |

| Case | Heap bytes requested, specialized / composed | Peak resident MB, specialized / composed |
| --- | --- | --- |
| Context 32 | 1.67 / 5.11 MB | 5.9 / 7.2 |
| Context 128 | 45.1 / 151.0 MB | 35.9 / 80.4 |
| Context 512 | 57.9 / 278.2 MB | 48.5 / 150.6 |

The [later one-thread measurement](../benchmarks/composable-gpt-88/README.md)
compares these values with the combined branch at `4e80dcb`. The
composed update took 0.65 to 0.72 times the specialized time there.
Both profiles predate the subsequent forward validation changes.

### CUDA tensors against the CPU operators and tape

Median of 5 windows, microseconds per call, from [benchmarks/cuda-tensors](../benchmarks/cuda-tensors/README.md) ([`windows.csv`](../benchmarks/cuda-tensors/windows.csv)), revision `ce7c18a`, RTX 3090. Small is B 64, K 128, N 128 and large is B 512, K 1024, N 512. The model is `z = x*w + b`, `loss = sum(z*z)`. Device forward includes copying parameters and batch, device backward includes reading the gradients back.

| Case | Small, CPU | Small, CUDA | Large, CPU | Large, CUDA | Large, CPU / CUDA |
| --- | --- | --- | --- | --- | --- |
| Add with broadcasting | 2.96 | 25.16 | 215.5 | 31.1 | 6.9 |
| Multiply | 2.94 | 23.32 | 216.4 | 34.2 | 6.3 |
| Sum over axis 0 | 4.49 | 26.60 | 184.6 | 41.2 | 4.5 |
| Matrix product | 112.8 | 28.2 | 27269 | 72.9 | 374 |
| Forward of the tape | 139.1 | 157.8 | 28789 | 2075.6 | 13.9 |
| Backward of the tape | 146.0 | 458.2 | 30456 | 3750.3 | 8.1 |

These times are from the earlier CUDA implementation. The subsequent
[scalar sum profile](../benchmarks/cuda-loss-98/README.md) records a
different revision and includes a noisy repeat. Each device call still
waits for its kernel. Later safeguards replay sums on the device when
the addition order could affect an exact zero or overflow boundary.

### CPU operators against a plain scalar loop

Median of 5 windows, from [benchmarks/operators](../benchmarks/operators/README.md) ([`windows.csv`](../benchmarks/operators/windows.csv)), revision `8251e4f`. The baseline is a plain Blood loop on the same data, not an optimized library.

| Case | Operator, µs | Plain loop, µs | Speedup |
| --- | ---: | ---: | ---: |
| `matmul_nt_128x256x128` | 331.2 | 3,758.7 | 11.35x |
| `matmul_tn_128x256x128` | 498.9 | 4,610.5 | 9.24x |
| `matmul_nn_128x256x128` | 538.3 | 4,338.2 | 8.06x |
| `matmul_nn_odd_65x255x127` | 328.5 | 1,885.2 | 5.74x |
| `matmul_tt_128x256x128` | 4,263.3 | 4,327.3 | 1.02x |
| `max_axis1_contiguous_256x1024` | 24.1 | 116.1 | 4.82x |
| `sum_axis0_contiguous_256x1024` | 183.3 | 749.0 | 4.09x |
| `sum_axis0_contiguous_16384x768` | 10,610.2 | 20,668.9 | 1.95x |
| `sum_axis1_strided_256x1024` | 205.0 | 435.2 | 2.12x |
| `sum_axis1_contiguous_256x1024` | 173.8 | 175.4 | 1.01x |
| `add_column_256x1024` | 228.0 | 461.8 | 2.03x |
| `add_strided_256x1024` | 640.5 | 623.5 | 0.97x |
| `add_contiguous_256x1024` | 230.9 | 207.6 | 0.90x |
| `mul_contiguous_255x1021` | 244.4 | 207.0 | 0.85x |

Contiguous `add` and `mul` are slower than the plain loop, and `matmul` with both operands stored transposed, `add` with a transposed operand and `sum` over the last axis gain nothing. These figures are for revision `8251e4f`. Issues #85 and #86 changed the `matmul`, `sum` and elementwise paths afterwards; see [the rerun against PyTorch](../benchmarks/pytorch-comparison-85-86/README.md).

### Not measured

- GPT training on the CUDA tensor tape. The specialized CUDA trainer uses a separate path.
- The composed GPT beyond the recorded shapes, including with task groups beyond the [three recorded cases](../benchmarks/composable-gpt-threads-99/README.md), and its time to a fixed validation target.
- The composed GPT on the CUDA trainer, and the CUDA trainer against the CUDA tape.
- The classifier and the custom layer: the checks time nothing and no report records a time for them.
- Other hardware and a rerun of the original three single-run profiles at the v3 revision.

## Limits of this page

- The CUDA column is one machine, one driver and device index 0. A real driver failure after the result was allocated, writes past the end of a result and concurrent use of one context are listed as unverified in [cuda-tensors.md](cuda-tensors.md#evidence).
- Rows marked (V) are asserted as exact text. The other refusals come from the cited tests, which assert the variant but are not rerun by `compatibility.ps1`.
- A request that is valid but larger than the free memory is not a `TensorError`, and the allocator's behavior in that case has not been tested.
- This page does not cover the v0.4.0 checkpoint and script compatibility. See [Release 0.4.0](release-0.4.0.md) and the changelog.
