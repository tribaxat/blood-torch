# PyTorch comparison protocol

Protocol for [issue #84](https://github.com/tribaxat/blood-torch/issues/84): where the v0.5 tensor API is faster than PyTorch, about equal or slower, on the same workloads, on CPU and CUDA. This file is written and committed before the first measurement. A change to a case, size, bound, count or rule after a measured run needs a new version of this protocol and a new run. Results go in a new directory under `benchmarks/` with their own README, as the [benchmark guide](../benchmarks/AGENTS.md) requires. They are not in this file.

PyTorch is a comparison tool here, never a dependency. Nothing in this protocol runs in CI, and no required check depends on Python. See [Matched comparison](matched.md) for the older CUDA comparison at equal quality, which this protocol does not replace.

## What is compared

| Side | What runs |
| --- | --- |
| BloodTorch | The v0.5 CPU [operators](operators.md), the composed GPT of [`gpt_tape.blood`](composable-gpt.md) and the specialized trainer of `gpt.blood`, and the [CUDA tensors](cuda-tensors.md) |
| PyTorch | Eager tensors and autograd. For the GPT also `torch.compile` of the model. For CUDA, PyTorch CUDA tensors and autograd, and `torch.compile` of the CUDA forward and backward |

The versions of every component are recorded with each run (see [Record](#record)). Only the combination named in a result applies to it.

## Cases

Sizes are fixed. FP32 throughout. PyTorch keeps `torch.set_float32_matmul_precision("highest")`, so there is no TF32 or reduced precision on either side. The CUDA `matmul` check verifies it on both sides (see [Correctness](#correctness-before-timing)).

### CPU operators

Case names are `<operation>_<variant>_<size>`, with size `s` (small) or `l` (large).

| Operation | Variants | Small | Large |
| --- | --- | --- | --- |
| `matmul` | `nn`, `nt`, `tn`, `tt` (`t` is a transposed view of the stored operand, not a copy) | 128 x 256 times 256 x 128 | 512 x 1024 times 1024 x 512 |
| `sum` | `axis0` (first axis, result of 1024 or 2048 values), `axis1` (last axis) | 256 x 1024 | 4096 x 2048 |
| `add`, `mul` | `contiguous` (same shape), `row` (second operand 1 x C), `column` (second operand R x 1) | 256 x 1024 | 4096 x 2048 |

That is 4 matrix cases, 2 reduction cases and 6 elementwise cases per size, 24 in all. Calls per window: elementwise and reductions 200 (small) and 5 (large), matrix products 100 (small) and 2 (large). Each case runs once with one thread and once with all threads (see [Threads](#threads)).

### GPT training update

One update is forward, mean cross-entropy over all targets, backward, global gradient clipping at 1.0 and one AdamW step. Rate 0.003, decay 0.05, betas 0.9 and 0.95, epsilon 1e-8, constant rate. The model is the byte GPT of `gpt.blood`: vocabulary 257, rotary positions, heads of 32 channels, causal attention, LayerNorm epsilon 1e-5, exact (erf) GELU, a 4x MLP, residuals, no biases on the head, and the head tied to the embedding table. PyTorch uses `GPT` of `verify/python_gpu.py`, the same model that [matched.md](matched.md) uses, which reads parameters in the order of the flat vector of `GPT.init`.

| Case | Layers | Width | Rows | Context | Calls per window |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gpt_l2w64_r16_c32` | 2 | 64 | 16 | 32 | 10 |
| `gpt_l2w64_r16_c128` | 2 | 64 | 16 | 128 | 3 |
| `gpt_l2w64_r4_c512` | 2 | 64 | 4 | 512 | 2 |
| `gpt_l4w128_r8_c128` | 4 | 128 | 8 | 128 | 2 |

| Variant | What it is |
| --- | --- |
| BloodTorch `composed` | `GptTape` with `GradTape`, layers, `ParamSet` and `Optimizer`: public parts only |
| BloodTorch `specialized` | `gradient` (one thread) or `parallel_gradient` (see Threads), then `AdamW.update` |
| PyTorch `eager` | The model run eagerly, `torch.optim.AdamW` and `clip_grad_norm_` |
| PyTorch `compiled` | `torch.compile(model)` with default settings. The loss, backward through AOTAutograd, clipping and the optimizer step run as in `eager`. Compilation happens before timing. If it fails, the case is reported unavailable with the reason |

Each report row pairs one BloodTorch variant with one PyTorch variant, so each GPT case yields four rows per thread setting. Version 4 adds `composed_groups` and two more rows in `all` ([Version 4](#version-4)).

### CUDA

The model of [CUDA tensors](cuda-tensors.md): `z = x*w + b`, `loss = sum(z*z)` (PyTorch writes `z * z`, not `z ** 2`, so both tapes hold one multiply of `z` by itself), with `x` of B by K, `w` of K by N and `b` of N.

| Geometry | B | K | N |
| --- | ---: | ---: | ---: |
| `small` | 64 | 128 | 128 |
| `large` | 512 | 1024 | 512 |

Cases are `cuda_<geometry>_<name>`: `add_bcast` (`z + b` on resident tensors), `mul` (`z*z`), `sum_axis0` (`z.sum(0)`), `matmul` (`x*w`), `forward` and `backward`. Operators work on tensors already on the device, and the result is released inside the window. `forward` copies `w`, `b` and `x` from the host, records the loss and releases the tape. `backward` replays backward on a loss recorded once and copies the gradients of `w` and `b` back to the host. That is 12 cases, in calls per window: small 200 for the operators, 100 for forward and 50 for backward. Large 10, 3 and 3.

For `forward` and `backward` PyTorch has two variants. `library` runs the model eagerly. `compiled` runs the same function through `torch.compile` with default settings, which on CUDA means Inductor with Triton kernels. Compilation, the correctness checks and one more call finish before the first window. The two variants alternate which goes first in each window, as in the GPT. If compiling fails, for example without Triton, the variant is reported unavailable with the reason. The operator cases have only `library`: a single operator gives a compiler nothing to fuse.

The CUDA programs of this protocol have no BloodTorch GPT case: the CUDA tape of v0.5 has no GPT. The specialized CUDA trainer is the subject of the [matched comparison](matched.md).

## Fixtures

One generator writes every input. The BloodTorch program `fixtures` mode writes the files, the PyTorch program only reads them, and each side reads the same bytes. The generator is a 64-bit linear congruential generator (`s = s*6364136223846793005 + 1442695040888963407`, wrapping) seeded from the file's position in its list.

- Operator and CUDA inputs: little-endian FP32 files `<name>.f32`, each element `k/4` with `k` an integer from -8 to 8, so values in [-2, 2] in steps of 0.25.
- GPT weights: `GPT.init(7)` of the BloodTorch library with the fixed rescaling of `verify/gpt-benchmark.blood.txt`, written as the flat parameter vector in FP32, `<case>.weights.f32`. PyTorch loads it into the model by parameter order. Tokens and targets: four batches per case of `(i*i*7 + i*13 + salt*5 + 3) mod 257`, little-endian U32 files `<case>.ids.u32` and `<case>.targets.u32`. These are synthetic.

The SHA-256 of every file, its size and the generator program's hash go in the record. Fixtures on a lattice make every sum and product of the operator cases exact in FP32 in any order: the largest operator sum has at most 4096 terms of at most 4 in magnitude, in steps of 1/16, which needs fewer than 24 bits. That is why those results can be required bit-equal.

## Correctness before timing

A case is not timed unless its check passes, and no case is timed until every check of the run has passed. The driver runs the BloodTorch side first, which writes its results to files, then the PyTorch side, which reads them and compares. Each timed process repeats its own check and stops before its first window if it fails.

| Case | Compared | Bound |
| --- | --- | --- |
| Operators on the CPU | Whole result, element by element | Equal, so `max |a - b| = 0` (`-0.0` equals `0.0`) |
| CUDA `add_bcast`, `mul`, `matmul` | Whole result | Equal. Add and multiply are single correctly rounded operations, and every product and partial sum of the matrix product fits in FP32 exactly |
| CUDA `sum_axis0` | Whole result | `max |a - b| <= 1e-6 * max |b|`. The large geometry can leave the exact range of FP32 in a column sum, so the order of additions may matter |
| CUDA `forward`, `backward` | The loss, of each PyTorch variant | `|a - b| <= 1e-5 * |b|`, about 100 times the rounding of a sum in a different order |
| CUDA `matmul` | The product of full-mantissa fixtures (`cu_rx_`, `cu_rw_`, not on the lattice), each side against a float64 product of the same files | `max |a - b| <= 1e-5 * max |b|` for each side. The lattice fixtures make every product exact, so they cannot show TF32 or another reduced precision. A TF32 product is off by about 1e-3 of the largest value and fails |
| CUDA `backward` | Gradients of `w` and `b`, of each PyTorch variant | `max |a - b| <= 1e-4 * max |b|`, as in `verify/cuda-tensors-benchmark.ps1` |
| GPT | Loss of update 0 | `|a - b| <= 1e-4` |
| GPT | Global gradient norm of update 0, before clipping | `|a - b| <= 1e-4 * |b|` |
| GPT | Gradient of every parameter, before the update | `max |a - b| <= 1e-4 * max |b|` of the same parameter |
| GPT | Loss and global gradient norm of updates 1, 2 and 3, on batches 1 to 3 after the earlier updates | Loss `|a - b| <= 1e-3`, norm `|a - b| <= 1e-3 * |b|`. AdamW's first step is a sign-like step, about the rate whatever the clip scale or the betas, so update 1 alone cannot show a difference in clipping or in the betas. The later updates can: their gradients are computed at weights that depend on the clipped, moment-averaged updates before them. The weights themselves are not compared, because a first step can differ by about the rate where a gradient is near zero. The losses and norms are what must agree |
| GPT | Clipping fires | The largest gradient norm of updates 0 to 3 is above 1.0, so the check can see the clip. A case where it is not fails |

The GPT bounds come from [Composable GPT](composable-gpt.md), which tests the composed model against the specialized one at 1e-5 for the loss and 1e-4 for gradients. Both BloodTorch variants and both PyTorch variants are compared. A failed check stops the run. Do not widen a bound to get a pass.

## Threads

Up to version 3 BloodTorch's tensor operators and the composed GPT run on one thread, whatever the machine offers. Version 4 adds a composed variant split into task groups in the `all` setting ([Version 4](#version-4)). The specialized trainer can split a batch by sequences. So each case runs under two settings:

| Setting | BloodTorch | PyTorch |
| --- | --- | --- |
| `1` | Operators and composed GPT as always. Specialized: `gradient` on one thread | `torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` |
| `all` | Operators and composed GPT unchanged, still one thread. Specialized: `parallel_gradient` over `min(rows, 8)` task groups. The worker caps groups at 8 | PyTorch's default thread count. The record states it, which is the physical core count on the test machine |

So in the `all` rows BloodTorch uses one thread for every operator and for the `composed` GPT, and PyTorch uses many. From version 4 the `composed_groups` rows split the composed GPT into the task groups of the specialized trainer. That is the honest comparison of what each library does by default. It does not say what a multithreaded BloodTorch operator would do. The CUDA cases have no thread setting, and PyTorch runs with its default. The thread counts actually in force are written to the output (`info` lines).

## Timing

- One process per case, per thread setting and per side. The driver alternates which side runs first, by round, and runs 3 rounds. A round is one process per side.
- In each process: 2 warmup windows, then 5 sample windows. A window times a fixed number of consecutive calls (the table of its case). The case's call counts are the same on both sides. Time per call is the window time divided by the number of calls.
- A case's sample is the 5 sample windows of each of the 3 rounds: 15 windows per side. Warmup windows are recorded and not used. Nothing is dropped, and slow windows stay in.
- Inside the timed region: the call, the allocation of its result, the creation of the transposed views, and the release of the result. For the GPT: forward, loss, backward, clipping and the optimizer step, with the tape and the gradient buffers. Outside: reading fixtures, building the model, and `torch.compile`, which finishes before the first window by running one update and then restoring the starting weights and a fresh optimizer. BloodTorch also starts timing from fresh weights and optimizer state.
- GPT batches rotate through the four batches by window and call index, the same way on both sides.
- Clock: `std.perf.now_ns` in BloodTorch and `time.perf_counter_ns` in PyTorch, both inside the process around the calls.
- CUDA: both sides call `Cuda.sync(0)` or `torch.cuda.synchronize()` before the clock starts and before it stops, and every window ends with that wait. BloodTorch's device calls also wait for their own kernel and free their result to the device, while PyTorch's calls are asynchronous and its allocator keeps freed blocks. The CUDA numbers therefore include that known difference. It is part of what the two libraries do, and the report does not remove it.
- GPU clocks are not controlled. Each CUDA case runs in a fresh process, so the first windows may run before the GPU leaves its idle clock. The two warmup windows are meant to absorb the ramp-up, and a case whose warmup is too short to do so shows as spread in its sample windows. The record has the SM clock at the start of every timed CUDA process (`info.csv`, `gpu_sm_clock_mhz_at_start`), and the side that goes first alternates by round so that neither side always inherits the warm clock.
- Operator results are not read inside the window, except that BloodTorch adds the first and last element of each result to a sink so the call is not dead code. PyTorch makes the same calls eagerly and cannot skip them.
- The machine must be idle. The driver refuses to start if a process named `bloodtorch-cpu`, `bloodtorch-cuda`, `bloodtorch-gpu`, `bloodtorch`, `check` or `torch_gpu` runs, if CPU load is 25% or more in any of four samples 250 ms apart, or if GPU utilization is 40% or more. It samples load before each pair of processes, using CPU readings for every case and GPU readings for CUDA cases. It checks the competing process names before each side. A busy set of samples is taken again every 2 s for up to 30 s, because the process the run started last can leave a few seconds of load behind, and the run stops only if no set within 30 s is quiet. The number of retries is in `environment.json` (`idle_guard_retries`). A measured run is done with nothing else building.

## Verdicts

For one case under one thread setting, with BloodTorch variant `B` against PyTorch variant `P`:

- `t(B)` and `t(P)` are the sets of time per call of the 15 sample windows of each side.
- `ratio = median t(B) / median t(P)`. Below 1, BloodTorch takes less time.
- **equal**: `ratio` from 0.95 to 1.05, **and** the min to max ranges of `t(B)` and `t(P)` overlap.
- **faster**: not equal and `ratio` below 1. **slower**: not equal and `ratio` above 1.
- A faster or slower verdict whose ranges overlap carries the note `ranges overlap`. It is a consistent shift that is not separated from the noise by every window, and it is not hidden.

The band of 5% is chosen before measuring: it is wider than the usual run-to-run spread of repeated windows on an idle machine and narrower than any difference worth acting on. The overlap rule stops a lucky median from calling noise equal. A ratio of 0.96 whose windows do not overlap is reported as faster.

The report script of the driver computes exactly this. It computes no mean, no confidence interval and no other statistic. If a result needs one, the protocol changes first.

## Report

Every case is reported with its verdict, including slower ones, with its raw windows in the record. Unavailable variants are listed with the reason (a missing compiler, a missing package). The README states which BloodTorch version produced each BloodTorch number and which PyTorch version produced each PyTorch number. A number is never carried over to another version, device, size or thread setting. Quality is reported next to speed in the form of the correctness figures: this protocol times equal updates from equal weights and does not train to a quality target. The [matched comparison](matched.md) does.

## Record

A run folder under `runs/` has, and the evidence directory under `benchmarks/` keeps:

- `environment.json`: revision and whether the checkout was clean, BloodTorch version, Blood and clang versions, MSVC and Windows SDK versions, CPU, cores, memory, OS, power plan, GPU name, driver and driver CUDA version, BloodTorch's CUDA toolkit, the cuBLAS version of each side (the file version of `cublas64_13.dll` for BloodTorch, `cublasGetVersion` through PyTorch's own handle for PyTorch), PyTorch's MKL library version, Python, PyTorch, its CUDA and cuDNN versions, Triton if present, default threads, hash of every program and of the library sources used, the guards, rounds and window counts.
- `fixtures.csv`: name, size and SHA-256 of every fixture file.
- `windows.csv`: every window of every process: side, thread setting, round, case, variant, phase, window index, calls, nanoseconds, nanoseconds per call.
- `checks.csv` and `unavailable.csv`: every correctness check with its bound and result, and every variant that could not run, with the reason.
- `info.csv` and `raw/`: thread counts in force and the output of every process.
- `report.csv` and `report.md`: the table, made by the report script.

The run folder has no usernames or local paths. Compilation messages are reduced to one line with paths removed.

## Known asymmetries

- BloodTorch's operators are one thread of Blood-generated code. PyTorch's call into MKL and its own kernels. The `all` rows compare one thread with many.
- PyTorch attention uses the fused `scaled_dot_product_attention`. BloodTorch composes scores, mask, softmax and mixing from tape operations. That is what each library offers for this model.
- `torch.compile` here uses MSVC `cl` as its C++ compiler, with a cache inside the run folder. Its first compile is slow and is outside the windows.
- The driver refuses a measured run with other than 3 rounds. Earlier drivers warned about a dirty checkout and recorded it. Version 3 requires a clean checkout for measurement. A smoke run (`-Smoke`) makes one call per window and one round. It checks that every script and case works and its folder says it is not for publication.

## Running it

```powershell
pwsh -NoProfile -File verify/pytorch-comparison.ps1 -Smoke    # checks only, nothing to publish
pwsh -NoProfile -File verify/pytorch-comparison.ps1           # measured run, on an idle machine
pwsh -NoProfile -File verify/pytorch-comparison-report.ps1 -Run runs/<folder>
```

The driver builds its own two BloodTorch programs inside the run folder. It needs the PyTorch reference environment at `.tools/torch-reference` (or `-ReferencePython`), and for the CUDA cases a CUDA 13 toolkit and an NVIDIA GPU, as in [GPU.md](../GPU.md#gpu-setup). `-NoCuda` runs the CPU cases only. CI never runs it.

## Version 2

Version 1 is everything above. The runs [`benchmarks/pytorch-comparison-v0.5.0`](../benchmarks/pytorch-comparison-v0.5.0/README.md) and [`benchmarks/pytorch-comparison-85-86`](../benchmarks/pytorch-comparison-85-86/README.md) used it, and the text above stays as it was for them. Version 2 adds two BloodTorch variants to the CPU operator cases ([#89](https://github.com/tribaxat/blood-torch/issues/89), [#90](https://github.com/tribaxat/blood-torch/issues/90)). Nothing else changes: the cases, sizes, calls per window, fixtures, windows, rounds, bounds, verdict rules and the GPT and CUDA cases are those of version 1, so a version 2 run stays comparable with both recorded runs. The run records `protocol_version: 2` in `environment.json`, and `report.md` says so in its header. A run without that field is version 1.

### New variants, CPU operators only

| Variant | What runs | Thread settings |
| --- | --- | --- |
| BloodTorch `parallel` | The `_parallel` form of the same operator: `matmul_parallel`, `add_parallel`, `mul_parallel` and `sum_parallel`, with `workers` equal to the number of physical cores in `environment.json` (`physical_cores`, 8 on the recorded machine). Allocates its result like `library` | `all` only. Not run in `1`, where one worker is the `library` call |
| BloodTorch `into` | `add_into`, `mul_into` and `sum_into`, writing into one result tensor allocated once before the windows. It is single threaded. There is no `matmul_into`, so the matrix cases have no `into` variant | `1` and `all`. The setting changes only PyTorch |

The existing `library` variant is unchanged and still runs in both settings. Inside one process the new variants alternate with `library` in each window. With two variants the one that goes first alternates, as in the GPT. With three the first variant rotates with the window index, so `parallel` also runs first and last. The worker count is recorded in `environment.json` as `parallel_workers` and written as an `info` line (`workers_parallel`); the BloodTorch process refuses a count of 0. The driver also fixes the variants and checks of each operator case in advance (`library`, plus `parallel` in `all` and `into` outside matmul) and stops the run if a case lacks one of them or its `parallel` or `into` check.

### Correctness for the new variants

Before timing, each new variant is checked as `library` is, and a failed check stops the run:

- Its whole result is equal to PyTorch's, bit for bit. The lattice makes every result exact, so the rule of `library` applies.
- Its whole result is equal to the BloodTorch `library` result, value for value (`-0.0` equals `0.0`, as in version 1). The BloodTorch process makes this check itself and prints it as a `check` line, since the PyTorch process does not see two BloodTorch results at once.

For `into`, the result tensor is filled with other values before the check call, so a result that only looks right because the tensor already held it fails.

### Report

Every new BloodTorch variant is paired with PyTorch `library`, with the verdict rules of version 1: a `parallel` row and an `into` row for each case that has the variant, next to the `library` row. So an `add` case in `all` has three rows (`library`, `parallel` and `into`), in `1` two (`library` and `into`), and a `matmul` case has `library` in `1` and `library` and `parallel` in `all`.

Timing boundaries differ between the variants, and the report says so with the rows:

- `parallel` times what `library` times: the call, the allocation of its result and its release, with the worker tasks inside.
- `into` times only the call. Its result exists before the first window and is reused by every call. PyTorch's operator allocates its result inside the window, and PyTorch's own `out=` form is not timed. So an `into` row is not like for like with PyTorch `library`. It shows what a caller who owns the result can save, which includes the page faults of a fresh large result. It carries the note `result allocated outside the window` and must not be quoted without it.

## Version 3

The [two complete runs at d5e579f](../benchmarks/pytorch-comparison-91-101/README.md) include the raw activity traces, validation results and a comparison with all four earlier runs. The [dedicated CPU diagnostic](../benchmarks/pytorch-comparison-91-101/cpu/README.md) alternates two Blood builds separately from this protocol.

The [two version 2 runs](../benchmarks/pytorch-comparison-87-90/README.md)
showed large differences between rounds of some CUDA cases. Version 3 keeps
the workloads, fixtures, call counts, timing boundaries, tolerances and
verdict rules above. Both sides use the same additional monitoring on CUDA.
Keep the existing idle guard and retry policy. Incomplete readings use the
same 30-second retry budget. Preserve refused attempts and retry logs.

### Plan and validation

Record the full Git revision and checkout status before building. Measured
runs require the same clean revision before timing and at completion.
The report requires a revision, a boolean dirty flag, start and finish
times, a positive timing duration and a retry count. Smoke runs can use
a dirty checkout and remain labelled as smoke.

Before running cases, write `protocol_version` 3 and the plan to
`environment.json`. A full run has 56 CPU case and thread combinations
plus 12 CUDA cases. `-NoCuda` omits only the latter. For each combination,
record both sides' expected variants, named checks and calls per window.
Require each check once before timing and once per timed round. Require all
warmup and sample indexes exactly once per side, variant and round.
Only PyTorch `compiled` can be unavailable. It must have an explicit
reason in the check phase and every round, with no timed windows. Reject
partial availability. Preserve failed attempts and all diagnostics.

The report independently reconstructs the plan from these rules and
compares it with the recorded plan, checks and windows before writing
verdicts. Reject missing, duplicate, unexpected or failed records.
Check each side's thread and worker records in `info.csv` against its
setting for the initial checks and all timed rounds. The PyTorch version
probe clears the same `OMP_NUM_THREADS` and `MKL_NUM_THREADS` overrides
as the default-thread jobs. A nonfinite GPT gradient difference or
reference magnitude fails the comparison before taking the maximum
across parameters.
Use the corresponding historical revision to report version 1 or 2 data.
The version 3 reporter refuses those folders.

### Activity and variation

For every timed CUDA process, sample device 0 with `nvidia-smi` at a
requested interval of 10 ms. Record the timestamp, GPU utilization and
SM clock in `gpu-activity.csv` with case, side and round. Retain the
initial clock in `info.csv`. Require at least one in-process sample.
Sampling spans setup and timed windows. Actual intervals depend on the
driver and OS. Device-wide utilization can cover several windows or
repeat between samples. It cannot identify competing processes or
attribute a delay to a particular kernel.

For each case, thread setting, side and variant, take the median time per
call across the sample windows of each round. Divide the largest round
median by the smallest. **Flag a spread strictly greater than 1.6** on
every affected report row, naming the side. Use the unrounded spread for
this decision. Keep all windows, the original pooled verdict and any
overlap or allocation note. As in version 2, the pooled verdict uses
window times per call rounded to 0.1 ns. The spread uses raw nanoseconds
divided by calls. A flag calls for investigation and stays
visible even if a later run is stable.

### Smoke checks

Run the driver with `-Smoke` and then the report as above. Use a copy of
the smoke records to demonstrate refusal of a missing variant and a missing
check. Exercise the Blood program with a valid worker count and with zero.
Test the 1.6 boundary and an above-threshold spread with synthetic data.
One smoke round tests the tools only and supplies no performance evidence.

From the checkout root, substitute the folder printed by the smoke run.

```powershell
pwsh -NoProfile -File verify/pytorch-comparison-tests.ps1 -Run runs/<smoke-folder>
```

The [negative tests](../verify/pytorch-comparison-tests.ps1) need the
locally built smoke executable, fixture directory and PyTorch reference
environment (or `-ReferencePython`). They test nonfinite gradients on
the CPU, missing run metadata and incorrect thread records. They write the
control and damaged copies under a new `runs/comparison-tests-*` folder.
Keep stderr logs local if they contain machine paths.

On 29 December 2026 the development smoke run on one RTX 3090 with
PyTorch 2.16.0+cu132 passed 492 initial checks and 492 repeated checks.
It produced 636 windows, no unavailable variants and 3,998 activity
samples across all 24 timed CUDA processes. The report contained 152 rows.
After review, the updated validator and reporter passed the same records
and rejected copies missing a variant, a check or a process's activity,
a duplicate window, contradictory results and a widened GPT loss bound.
One worker passed and zero returned `std.Malformed`. Synthetic spreads
of 1.6 and 1.600001 left only the latter flagged. A separate test with
a sampler that exited early confirmed the revised driver rejects it.

## Version 4

Version 3 is everything above. The [two runs at d5e579f](../benchmarks/pytorch-comparison-91-101/README.md) used it, and the text above stays as it was for them. Version 4 adds one BloodTorch variant to the four GPT cases in the `all` thread setting ([#99](https://github.com/tribaxat/blood-torch/issues/99)). Everything else is that of version 3: the cases, sizes, calls per window, fixtures, warmup and sample windows, rounds, bounds, verdict rules, idle guard, GPU monitoring and the CUDA cases. The `composed` and `specialized` variants run as before in both settings. The run records `protocol_version: 4` in `environment.json`, and `report.md` says so in its header. The version 4 reporter refuses earlier folders. Report version 3 data with the reporter at `d5e579f`.

| Variant | What runs | Thread settings |
| --- | --- | --- |
| BloodTorch `composed_groups` | The composed GPT of `composed`, with `GptTape.parallel_backward` over `min(rows, 8)` task groups in place of `loss` and `backward`, then the same `Optimizer` step and `zero_grad`. That is the group count of `specialized` in `all`: 8 groups for 16 and 8 rows, 4 for 4 rows | `all` only. With one group it would be `composed` |

- **Correctness.** The BloodTorch process writes the update-0 gradient and the four loss and norm pairs of `composed_groups` as it does for `composed`. The PyTorch process compares both PyTorch variants with them by the GPT bounds of version 1, and a failed check stops the run. With more than one group the bits differ from `composed` by roundings, see [threads](composable-gpt.md#threads). The bounds stay the same.
- **Thread record.** The BloodTorch process writes the group count as the `info` line `threads_composed_groups`. The plan requires it in `all` for the initial check and every timed round, with the value above.
- **Order.** In `all` the three BloodTorch variants of a GPT case run in one process, on its default `PoolTasks` pool. Window `i` runs `specialized`, `composed` and `composed_groups` rotated left by `i mod 3`, so the first one changes with the window index, as for the operator variants of version 2. In `1` the two variants alternate as before. So in `all` the `composed` and `specialized` windows have other neighbours than in version 3.
- **Report.** Each GPT case in `all` has two more rows: `composed_groups` against `eager` and against `compiled`. A full run has 160 rows, 144 with `-NoCuda`.

The [smoke checks](#smoke-checks) are those of version 3. `pytorch-comparison-tests.ps1` also refuses copies that lack a `composed_groups` window, its check or its group-count record.

## Specialized trainer diagnostic

The [alternating rebuilds](../benchmarks/specialized-95/README.md)
did not reproduce the historical 0.74–0.80 ratio.

Repeat this historical diagnostic at `e0148d3`. Its unchanged-source
guard intentionally refuses later revisions with different library
training validation in `training.blood`.

For #95 run `pwsh -NoProfile -File verify/specialized-comparison.ps1` alone
on a clean checkout. This separate CPU experiment compares three unmodified
Blood programs built in release mode from Git archives. Use `1c0a091` as the
baseline, `a488aa8` for the original version 2 measurements, and the current
commit. Verify identical specialized trainer sources and match all 38
generated fixtures to the version 2 manifest before timing.

Use the four GPT cases above on one thread and with the default group
count. For each case and setting run all three revisions consecutively
as separate processes in three rounds, rotating the first revision with
case and round. Apply the CPU idle guard before setup and each group of
three processes and check competing programs before each process. Keep
the programs' original alternation of composed and specialized updates.
Require the same specialized gradient and four loss and norm pairs
bit for bit across revisions and rounds for each setting.

Keep all windows. Compare the median of the 15 specialized samples per
revision, case and setting, and inspect all three round medians. Divide
the historical and current times by the baseline time. Check whether
the earlier 0.74–0.80 ratio recurs across the four default-thread cases.
Report partial reproduction and outliers individually. A changed
machine or software environment can prevent identifying a historical
cause. This diagnostic supplies no PyTorch verdict.
