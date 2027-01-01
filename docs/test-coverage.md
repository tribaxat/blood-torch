# Behavior coverage

Use this map before changing a contract. It records which checks exercise a
behavior and where evidence is missing. A passing example alone cannot
establish all error paths. There is no line or branch percentage here.

## Reproduce the checks

Use PowerShell 7.4 or later at the checkout root with the [pinned tools](stack.md#commands).
For focused Blood tests, set the compiler environment from that guide first.

```powershell
$env:BLOOD_NO_VERDICT_CACHE = '1'
pwsh -NoProfile -File build.ps1 -CheckOnly
if ($LASTEXITCODE) { throw 'Workspace check failed' }
.tools/bin/blood.exe test --list
.tools/bin/blood.exe test -k translation
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File runtime/build.ps1
foreach ($test in 'cli','adapters','inspection','worker-boundaries','worker_errors','profile-replay','snapshot-writers','vision_inputs','vision_patches') {
    pwsh -NoProfile -File "verify/$test.ps1"
    if ($LASTEXITCODE) { throw "$test failed" }
}
```

The nine scripts above are local checks. Run the additional checks from the
[CPU workflow](../.github/workflows/cpu.yml) and [verification guide](../verify/AGENTS.md)
for the areas touched. A zero-match Blood filter exits with code 2.
Use a fresh folder under `runs/` for generated models and fixtures.

## Library

Source and test names in this table omit the root `.blood` extension.
`test "…"` declarations are discovered by Blood. Keep new focused tests in
`<area>_tests.blood` in namespace `bloodtorch`. Extend an existing suite when
it already owns the behavior. The last column names extra scripts under `verify/`.

| Source | Behavior and counterexample | Blood tests | Extra checks |
| --- | --- | --- | --- |
| backend_contract | Device requests and their refusals, CPU adapter allocation limits, unsupported dtypes and operations, dispatch counts and the diagnostic. A refusal is compared with live bytes, peak and counters, then with a control that succeeds. | backend_contract_tests | backend.ps1, and with -Gpu the CUDA adapter in gpu/backend_cuda.blood |
| conformance | Measures with separate tolerances (equal, off by one element, wrong length, non-finite, empty), the BF16 and FP16 limits derived from the unit roundoff, a sign flip that moves a weight by twice the rate, the AdamW step bound and its Cauchy-Schwarz limit, the element-wise update bound (inside for every device gradient within the first-moment limit, exceeded beyond it), a comparison with a limit per element, and the update recomputed from the moments with decay and rate controls, the pinned fixture with answer masks, a repeated row, a shared prompt and padding, mask refusals, the reference gradient with padding and masked targets, repeated rows and chunk reduction, the first-moment relation used on hardware, checkpoint reload bit for bit and its refusals, and refused inputs that leave the reference usable. | conformance_tests | conformance.ps1, and with `-Gpu` the CUDA trainer against the reference |
| tensor, views | Ownership, aliasing (including direct, named and cloned output views passed to `add_into`), shapes, strides, empty and oversized layouts, invalid indexes | tensor_tests, views_tests | tensor.ps1, compatibility.ps1 |
| operators | Scalar references, broadcasting, strided matmul, reduction tails, IEEE division, allocation bounds, parallel bit equality, caller-supplied result reuse and shape refusal | operators_tests, operators_into_tests | tensor.ps1, compatibility.ps1 |
| tape, tape_ops, tape_views, gradcheck | Finite differences, shared gradients, gradient parts and their refusals, stale values, [shared digest mutations](autograd.md#holes-and-how-they-are-closed), refused operations and custom rules | tape_tests, tape_ops_tests, tape_views_tests, tape_custom_tests | tensor.ps1, custom-layer.ps1 |
| layers, attention_ops, gpt_tape | Embeddings, tied weights, causal masking, composed versus specialized GPT updates, and batch splits with equal bits across scheduler widths and the refusals of one tape | layers_tests, gpt_tape_tests | examples.ps1 -Local |
| gpt2_tape | Frozen GPT-2 shape on the tape: logits and loss against the frozen CPU forward, also on GPT-2-scale weights with nonzero biases and gains at the same bounds, refusals, 1024-position table and causality, adapter gradients against finite differences, no gradient for and no change of the model, frozen adapter entries and `NoTrainable` | gpt2_tape_tests | gpt2_tape.ps1 (GPT-2 small, several GB, outside CI): GPT-2-scale weights and a control at 2e-5, a perturbed stress fixture against float64 within a derived bound, finite gradients at 1024 positions |
| lora | LoRA over the frozen GPT-2: spec, rank, scaling and initialization with their refusals, zero `B` as the frozen base bit for bit, adapter gradients against a dense gradient and finite differences (each with a counterexample), selection and the refusals of `forward_lora`, merged weights against the adapter forward and through a BTP1 file, base hash after each operation and exact predictions after unloading, save, load and resume bit for bit, BTL1 refusals of another base or tokenizer and of damaged bytes, held-out loss on a generated rule | lora_tests | lora.ps1 (GPT-2 small, several GB, three processes, outside CI): held-out loss, hash of the base after each operation, unloading, adapter-only and merged reload and refusals in new processes, resume. Its second bound on the logits against a float64 forward (first bound failed by 9 percent on the adapter forward, kept in the record) passes at this size, loosely ([guide](lora.md#the-second-bound-derived-after-the-failed-run-and-before-the-next-one)) |
| btp2 | BTP2 round trip at 1, 64, 128 and 200 position rows, every header field refused by its own edit with its own typed error, declared sizes against the shape and the file length, a 56 byte header that declares 6 GB refused before allocation, the writer's refusals, a BTP1 reader refusing BTP2 at offset 0, BTP1 against BTP2 state, identity 0 refused by reader and writer, byte-level packing, merges and length checks, and a 200-row file loaded into `Gpt2Tape.with_positions` | btp2_tests (root), runtime/btp2_file_tests (staged by btp2.ps1) | btp2.ps1 (small shape, needs the CPU worker build, runs in CI): the root modules added by Git URL with only the Scheduler grant check without file access, loads within the stated memory bound, ten edits of the file refused, the same logits as BTP1 in the worker, wrong, missing and zero identity refused; `-Xl` (GPT-2 XL shape, 6.23 GB, bigmem lock, outside CI) records the peak |
| qwen3 | Qwen3-4B configuration from its options, each required option removed in turn, unknown, repeated and unsupported options, head ratio, 398 tensor names and shapes, each tiny tensor removed in turn, extra, repeated, transposed and mistyped tensors, the float64 reference against a case worked out by hand and a second formulation (each with a counterexample), causality, fixture identity and input refusals. Not compared with an independent implementation or real weights | qwen3_tests | None |
| grouped_attention | FP32 grouped-query attention with the Qwen3 rotary layout: the turn against closed-form values and its inverse, the forward against a dense float64 reference and the Qwen3 reference attention over six head groupings and four lengths, all 66 windows of an 11-position sequence (prefixes, suffixes, middle) against the dense reference and bit for bit against the whole sequence, gradients against central differences, shared key and value gradients against repeated heads and split windows, causality, each with a counterexample (adjacent pairs, theta 10,000, heads dealt out in turn, queries from position 0, no mask), and the refusals of head ratio, shape, window and lengths, including a theta below 1 whose rotary angle overflows (theta 1e-307, head width 1024, position 128) against finite turns and attention from theta 1. Not compared with PyTorch or real weights | grouped_attention_tests | None |
| params, optimizers, adamw | Shared and frozen parameters, clipping, schedules, malformed state and replay | params_tests, optimizers_tests, checks | classifier.ps1, optimizers.ps1 |
| gpt, attention, kernels, memory | Shape limits, bit-exact projection gradients across tiles and tails, residual gradients, recomputation, batch isolation, causal memory and loss stability | checks, training_tests, gpt_tape_tests | config.ps1, attention.ps1, batches.ps1 |
| budget, training | Precision limits, memory estimates (including one gradient vector under accumulation), weighted gradients, averaging, refusal and replay. `budget_tests` check the 2^32-element limit of the logits and of the attention scores (reachable at width 4,096 since the [1.4e9 ceiling](memory.md#model-ceiling)), the parameter ceiling just below and above 1,400,000,000 and the former 150,000,000, the three 1.28e9 shapes with recompute and one gradient vector (plan, shortfall on a 24 GiB device, batch cap of rows, context and vocabulary), and the 2^32-byte workspace with a CUDA-supported plan, each just below and above, and the gradient-write counter of in-place accumulation with a valid sequence and one overwrite each of a product, a kernel store and a clear | training_tests, budget_tests | memory.ps1, precision.ps1, accumulation.ps1, accumulate_in_place.ps1, large_workspace.ps1, model_ceiling.ps1, recompute.ps1, default_identity.ps1 |
| random, stories, tokenizer | Seeded draws, shifted targets, distinct documents, Unicode, merge order and external word boundaries by letter and number category | stories, training_tests, tokenizer_tests | vocabulary.ps1, stream.ps1, worker-boundaries.ps1 |
| cpu_decode | Last-token logits bit equal to `GPT.forward` on 4x128 and 12x768 models, greedy and seeded sampling, rebuild after a new stamp, a restore or a different prefix, a stale stamp as the counterexample, windows past the cache size | cpu_decode_tests | decode_cpu.ps1 |
| checkpoint, model_io | BT01–BT03, BTR1–BTR3, BTP1, invalid headers, writer agreement and exact CPU resume; a `24x2048` continuation length at vocabulary 32,768 above four times 2^32 bytes with its u64 parameter count, against a small shape below 2^32 | checks, training_tests | resume.ps1, snapshots.ps1, snapshot-writers.ps1, v040-checkpoints.ps1, worker-boundaries.ps1; snapshot_large.ps1 (local, bigmem lock) writes, reloads and writes again a 19,346,063,428-byte `24x2048` file byte-identically within the [stated memory bounds](snapshots.md#verification) |
| runtime/snapshot_file | The space reservation before a save's first byte: 10 TiB refused with no file left, and a reservation that fits sets the final length before the data fills it from offset zero (NTFS with 4 KiB clusters and under 10 TiB free) | runtime/snapshot_file_tests (staged by snapshots.ps1) | snapshots.ps1 (in CI). No check produces a full volume, so the worker's `disk_space` reply is covered through these tests only |
| adapter, translation | Rank-four and recall gradients, target-only writes, history reset, BTA1 round trip and malformed data | training_tests, translation_tests | adapters.ps1 |
| concordance, inspect | Suffix backoff, local repetition, row isolation, index checksum and context truncation | concordance_tests, training_tests | inspection.ps1 |
| paired, paired_scenes | Channel order, 0 to 1 normalization, UTF-8 ids and target masks, identity and digest, refusals of nonfinite, out-of-range, mismatched and oversized input before allocation, the deterministic scene fixture, whole-composition splits and shared-scene refusals | paired_tests | vision_inputs.ps1 |
| reference | Exact IDs for empty, multilingual and whitespace text, both context boundaries with and without a digit merge, refusal of shortened boundary cases, rows and greedy tokens bit equal to the cached decoder, equal bytes after a reload, an averaged state checked with its exported file, a swapped token order and a swapped position mapping each refused, each damaged field, another model, tokenizer or version refused, a model file with a changed header, weight or length refused before loading, unsupported models | reference_tests | None. Run `reference` and `reference-check` [by hand](reference-fixtures.md#create-and-check) for a clean process |
| portable | The 2 × 64, 257-ID rotary preset and its seeded initialization against `small`, with another seed as a counterexample, versioned BT03 and BTR3 next to the unchanged BT01 and BTR1 writers, the implicit row count with other explicit counts refused, an exact resume after one update, the reloaded inference file's reference trace against the file of one update earlier and damaged fixtures, averaged files next to the unchanged BTR2 writer, and typed refusals of memory, readouts, imported positions, merges, other shapes, batches, values, seeds and the wrong family, in the [documented order](portable-preset.md#unsupported-graphs), with seeds checked first on load and non-finite loaded values reported as `Format` | portable_tests | None. The trace check skips the negative controls ([why](portable-preset.md#reference-trace)) |
| patches | Patch order and channel-first flattening against hand values and the whole reference scene, positions and bias, the trainable count and workspace, gradients of pixels, weights and positions against finite differences with a wrong gradient as the counterexample, and refusals of sizes, overflow and shapes that leave parameters and tape unchanged | patches_tests | vision_patches.ps1 |

For example, when editing [Translation.apply](../translation.blood), extend
[translation_tests.blood](../translation_tests.blood) using the [root conventions](../AGENTS.md#files-and-tests).
The translation filter above selects two tests at `1fa3927`. One checks two
target IDs against hand-computed logits, verifies all other logits stay unchanged
and catches history leaking into the next row. The other rejects malformed BTA1
files, including duplicate IDs and truncated weights. Follow with
[adapters.ps1](../verify/adapters.ps1) to catch mistakes in worker integration.
Keep the [readout description](../runtime/README.md#files-and-recovery) current.

## Executables and workers

The [worker](../runtime/worker.blood) shares its dispatcher between
[cpu](../runtime/cpu/backend.blood) and [cuda](../runtime/cuda/backend.blood).
The table includes all 28 operation names at the baseline. A CPU result applies
to the shared protocol only. Check device-specific implementations separately.

| Entry point or operations | What to verify | Checks under `verify/` |
| --- | --- | --- |
| CLI main and files | `config`, `plan`, `train`, `train-v3`, `score`, `eval`, overwrite refusal and malformed checkpoints. `reference` and `reference-check` have no script yet | config.ps1, memory.ps1, cli.ps1 |
| Open, `plan`, `context` | Model defaults, budgets, refusal without replacing the job, frozen model restrictions | config.ps1, batches.ps1, memory.ps1, worker-boundaries.ps1 |
| Opening reply fields | Order and values of the old fields, version, protocol, limits against source constants, refusals beyond a limit with the `open_failed` reply, CUDA device name and memory | worker_handshake.ps1, training_tests |
| [Predictor descriptor](../runtime/README.md#predictor-descriptor) | Exact JSON equality across byte, merged, memory and reattached index reloads. Missing and disabled components, combined readouts, frozen identity, precision, average, unsupported versions and formats | [training_tests.blood](../training_tests.blood) with `.tools/bin/blood.exe test -k "predictor descriptor"` after [session setup](stack.md#commands). These exercise the encoder and version selection in memory. The handshake script checks the default opening reply only. |
| `step`, `save`, `restore` | Invalid offsets and windows, snapshot geometry, tokenizer match, profiling refusal and next loss and state | batches.ps1, snapshots.ps1, resume.ps1, profile-replay.ps1, vocabulary.ps1 |
| Worker `device` option | Served requests on each worker (`requested`, `device_info` and a step equal to the default), nine refused requests (wrong device, `cuda:1`, malformed, non-string) with `open_failed`, the named reason, no file, and the same next session. A budget and a missing base file in the same request prove the device is checked first | worker_device.ps1 (CPU part in CI) |
| Typed [worker errors](../runtime/README.md#errors) | Unknown `op`, `generate`, `score`, `save`, `step`, `fit` and `teacher` refusals: the reply names the error, the worker lives, and snapshots before and after match a control byte for byte. `snapshot_budget` names the file's bytes and the limit. The open-time `open_failed` reply | worker_errors.ps1, snapshots.ps1, worker-boundaries.ps1 |
| `begin`, `micro`, `cancel` in accumulate | Weighting, incomplete state, invalid masks and counts, retry against a clean two-chunk snapshot | accumulation.ps1, precision.ps1, worker-boundaries.ps1 |
| `teacher`, `fit` | Rehearsal, batch geometry, long contexts and vocabulary compatibility | attention.ps1, batches.ps1, vocabulary.ps1 |
| `stream`, `encode`, `score` | Byte boundaries, BPE, partial windows, bounded host streaming and cursor recovery | worker-boundaries.ps1, stream.ps1, vocabulary.ps1, batches.ps1 |
| `score` with `cuda` | CPU agreement at every window and batch boundary, square and tiled attention, current weights after an update, restore, rehearsal and context change, exact budget boundary | decode.ps1 |
| `logits`, `generate`, `prefill`, `decode`, `reset` | Absolute positions, seed replay, unavailable CPU cache, CUDA invalidation and fallback | worker-boundaries.ps1, decode.ps1 |
| `generate` on the CPU | Greedy text equals an uncached `logits` oracle for 200 tokens past the context, after steps and after a restore. Seeded sampling replays and equals a worker built before the cache with `-Reference`. Not covered: adapters, index and translation, which skip the cache | decode_cpu.ps1 |
| `adapt`, `load_adapter`, `save_adapter`, `clear_adapter` in adjust | Readout changes the score, clearing restores baseline, fresh process restores adapted score, base bytes remain identical | adapters.ps1 |
| `index`, `read`, `ablated`, `xray` | Known continuation, corrupt checksum, four ordered losses, isolated head masking on live and averaged models and normalized attention | inspection.ps1 |
| `projection`, `quiz` in lessons | Score answer tokens only, reject wrong batch sizes, compare folded exports with and without averaging and preserve the live model | inspection.ps1 |

The local CPU worker checks and [resume.ps1](../verify/resume.ps1) use
[worker-fixture.ps1](../verify/worker-fixture.ps1).
A recoverable error must appear at the expected reply index. A fatal request
runs last in its own session and must give the expected diagnostic and exit.
A fatal opening request also gets one `open_failed` reply.
A missing reply or failed process in a successful session fails the check.

## CUDA, packaging and tools

- Run `verify/corpus_record.ps1` after changing [corpus/](../corpus/README.md). It reads the record and manifest, needs no build and downloads nothing. It rejects a choice link that is not an https GitHub issue comment URL, a risk acceptance that is pending or lacks the owner, a date or such a link, a malformed or duplicate manifest entry, a missing read date, an unclear part status, a step that adds documents or breaks the count chain, and a changed or missing shard byte, and finds planted copies of held-out and benchmark text and a near-duplicate pair in 19 synthetic documents. It also rejects filled counts that do not match the run (the rows, the subset, the held-out documents, the overlap, benchmark and near-duplicate removals and the benchmark row count), a count after a pending step, a benchmark file without a valid hash or licence status, a benchmark use other than decontamination, without a tool version or command, and an isolation check whose planted copy survived or that has no control. With `-Shards` it hashed the two downloaded shards and matched the manifest; with `-Benchmarks <folder>` it re-hashes the 13 benchmark files against the record, and without it those hashes and the licence statuses are checked for shape only. The counts come from `verify/corpus_counts.py`, a record-only helper that needs Python and pyarrow and is not run by CI. Its indexed removals matched a quadratic reference on 2,206 real documents, and that comparison is recorded, not re-run by the check.

- Follow the [Vulkan guide](../vulkan/AGENTS.md) for `bloodtorch-vulkan.exe check`. It compares 70 matrix products, plain, transposed, batched, split along k and with every training shape of widths 64 to 320, with a float64 CPU result under the bound of the CUDA tensor check, GELU with its slope on special values and the hidden layers of widths 64 and 320, and the forward and backward pass of layer norm on 9 shapes, each under [its own bound](vulkan.md#check), then the first two training updates of the three presets, 8 × 320 and a batch with partial workgroups against the CPU model within the limits of the CUDA check, and AdamW alone against float64. On macOS the program is `bloodtorch-vulkan` and needs the [setup with the Vulkan SDK](vulkan.md#macos). `devices` reports a computer without Vulkan as `vulkan unavailable`. Not in CI, which has no GPU. [vulkan-benchmark.ps1](../verify/vulkan-benchmark.ps1) times training shapes on Vulkan and, where installed, cuBLAS and PyTorch, and fails if a PyTorch product misses the bound. It runs on Windows and macOS. `vulkan-torch-variants.py` and `vulkan-torch-ramp.py` there repeat two side trials of the [PyTorch record](../benchmarks/vulkan-torch-780m-108/README.md). The second needs CUDA or ROCm.
- [gemm_bench.ps1](../verify/gemm_bench.ps1) times `cublasSgemm` against BF16 `cublasGemmEx` at 2048×4096×1024 and 2048×2048×2048 on the RTX 3090 for [#135](https://github.com/tribaxat/blood-torch/issues/135), after checking that both give the same product within 1e-4 of the largest value. Protocol: [gemm-bench.md](gemm-bench.md). `-SelfTest` runs without a GPU, accepts one synthetic record and rejects nine (no driver, no clocks, no maximum clock, no BF16 rows, a missing window, zero times, text for times, no windows file, no raw file). Not in CI. The measurement is recorded in [benchmarks/gemm](../benchmarks/gemm/README.md).
- [recompute.ps1](../verify/recompute.ps1) also checks that the CPU worker answers `recompute:true` with one `open_failed` reply and exit 1, and that the next session opens.
- [recompute_timing.ps1](../verify/recompute_timing.ps1) times the CUDA worker's step at 24x512, 2 rows and context 512 with and without recompute for [#131](https://github.com/tribaxat/blood-torch/issues/131), in six processes, three of each, on the RTX 3090. Needs `runtime/build.ps1 -Gpu` and an idle GPU. `-Smoke` only shows that the driver works and is never evidence. Not in CI. The measurement is recorded in [benchmarks/recompute-cost-131](../benchmarks/recompute-cost-131/README.md).

- Follow the [CUDA guide](../gpu/AGENTS.md) on an idle GPU. The trainer checks
  exercise main, train, plan, session, cuda, emit, ops, attention_gpu, tiled,
  recall and vocabulary against a CPU update. Test the three presets, both
  learned-memory shapes and `check-batch 8x320 4 128`.
  `check-recompute 4x128 16 128`, `8x256 8 256` and `24x512 2 512` compare the recompute graph with the default one and the CPU.
- Run `verify/model_ceiling.ps1` after the root build for the [model ceiling](memory.md#model-ceiling): nine named planner tests, the CPU `plan` of `24x2048`, `20x2240` and `32x1792`, the exact ceiling against one vocabulary row above it, and the plan below the former ceiling against the v0.6.2 output. With `-Gpu` (alone, under the GPU lock) it builds the three graphs at the full shape without a device and compares plan with allocation, opens downscaled accumulating recompute graphs on the device, and checks the worker refusals with their shortfall. CI runs the CPU part. It does not train or allocate a model near the ceiling.
- Run `verify/large_workspace.ps1 -Gpu` alone on an idle GPU with at least 22 GiB free. It repeats the [20 GiB workspace check](large-workspace.md) (load, one captured graph and replay, gradient norm against FP64 within 1e-4, moments past 2^32 elements, four refused counterexamples, each output kept) after running the five planner tests. Without `-Gpu` it runs only the planner tests, which CI runs through `build.ps1`. Not in CI.
- Build the CUDA worker and run the starred scripts in the verification guide
  with `-Gpu`, except the large ladder. These cover distill and precision.
  Run `decode.ps1` for cached decoding and batched scoring, and `cuda-tensors.ps1` for tensor_cuda
  and tensor_cuda_tape. The [CUDA tensor check](cuda-tensors.md#check)
  exercises per-context allocation and free faults, bounded reuse, and gradient
  replay after a failed eviction. Keep the [numerical limits](baseline.md#what-must-match).
  [cuda-tensors-benchmark.ps1](../verify/cuda-tensors-benchmark.ps1) times the
  [resident scalar sum](cuda-tensors.md#measuring) and the full forward pass separately.
  The scalar correctness cases check both grid sizes and repeated cancellation
  within a lane and across blocks without changing the CPU comparison bounds.
  The [CUDA suite](cuda-tensors.md#check) also checks exact zero and overflow
  boundaries, a refused release through a different context, mixed-context
  tape leaves, and singleton broadcasts over shared matrix products.
- `backend.ps1` runs the 8 `backend` tests of [backend_contract_tests.blood](../backend_contract_tests.blood) and requires all to run and pass. With `-Gpu` it builds [backend-cuda.blood.txt](../verify/backend-cuda.blood.txt) against the staged library and runs 32 CUDA cases alone on the GPU: refused devices, allocation limits, unsupported operations, a foreign tensor, bit equality with the CPU adapter and the dispatch counters, each refusal checked against live bytes and counters. See the [backend contract](backend.md#check). The CUDA cases are not in CI.
- `conformance.ps1` runs the 20 `conformance` tests of [conformance_tests.blood](../conformance_tests.blood) and requires all to run and pass. With `-Gpu` it builds [conformance-cuda.blood.txt](../verify/conformance-cuda.blood.txt) against the staged library and runs 63 measures and 50 cases alone on the GPU, then the same 63 measures again for BF16 and FP16 with their [derived limits](conformance.md#limits-for-bf16-and-fp16) and the [element-wise update bound](conformance.md#second-derivation-the-update-of-a-mixed-run), plus the update from the device's own moments (69 measures, and 57 and 51 cases, fixed by the code). In the [second run](../benchmarks/conformance-55-update/README.md) every measure passes and 20 counterexamples of the two mixed dtypes (a bound of another format that does not refuse a mixed result) fail, so the script still exits with an error; the [first run](../benchmarks/conformance-55/README.md) is superseded. The FP32 part: inference, one update and its reduction over one, two and four chunks, clipped and unclipped steps, the next step and a replay, save and reload in both directions through files, refusals, views and cleanup. Each comparison is checked against a control that must be refused. See the [conformance suite](conformance.md).
- [worker_notices.ps1](../verify/worker_notices.ps1) builds both workers and compares the [notice inventory](worker-notices.md) with them: the `.dll` names in each executable, any DLL beside it, every listed notice file, the sizes and SHA-256 of the executables, the cuBLAS DLLs and the `.tools` notice files, the Blood version, the cuBLAS file version and library version, the form of the CUDA Toolkit row, and (when toolkit 13.5 is installed) the recorded 13.5 DLL hashes. It refuses a removed row, a listed DLL the file lacks, a CUDA worker without cuBLAS, a missing notice file, a term not marked unverified, a DLL beside the worker, a changed executable or cuBLAS or notice hash, a changed size, another Blood version, another cuBLAS file or library version, a missing or empty CUDA Toolkit row, a toolkit row that claims a release the files do not show and a changed toolkit 13.5 hash. It needs the CUDA 13 DLLs (`-CpuOnly` skips the CUDA worker) and is not in CI.
- The root build exercises the workspace, CLI, one-step and tensor packages.
  `gpu/library.ps1 -Run` builds the CUDA example. Classifier, custom-layer and GPT
  consumers have separate scripts. `examples.ps1 -Local` checks local sources,
  while `consumer.ps1 -Revision <sha>` needs a pushed commit. `candidate.ps1`
  archives committed HEAD and cannot validate pending files.
- `bootstrap.ps1` supplies the pinned tools. The root, worker and GPU builds
  use `scripts/windows.ps1`. Build the staged consumers separately when
  changing their copy lists. The archive smoke tests a clean source tree using
  the existing toolchain.
- [build-inputs.ps1](../verify/build-inputs.ps1) creates a disposable local
  repository with synthetic text. It checks that the root build ignores a
  type error under `runs/`, preserves an existing package manifest and
  rejects the same type error in a root source. The archive reader accepts
  UTF-8 with a BOM and names the file with a lone invalid byte. Run
  `candidate.ps1` on the committed tree for the full positive case.
- `test-baseline.ps1` runs `check-baseline.ps1` against archived data and
  deliberately damaged copies. `ladder.ps1` without flags exercises the small
  CPU case. Keep published [benchmark evidence](../benchmarks/AGENTS.md) unchanged.
- Optional references include `parity.ps1` with the C++ CPU reference and
  `pytorch-comparison.ps1 -Smoke` with the Python reference and CPU/CUDA Blood
  fixtures. Use `pytorch-comparison-report.ps1 -Run <folder>` only after a
  complete run. [Protocol v3](pytorch-comparison.md#version-3) checks the
  plan independently in the report, samples GPU activity during CUDA cases
  and flags round-median spreads above 1.6. [Protocol v4](pytorch-comparison.md#version-4)
  adds the composed GPT split into task groups. After a local smoke run,
  run `pytorch-comparison-tests.ps1 -Run <smoke-folder>` with its original
  fixtures and executable to check missing variants, checks and GPU samples,
  a missing `composed_groups` window, check or group count,
  duplicate windows, spread thresholds and zero workers. Smoke results
  establish script functionality only.
- The local [matrix profile](operators.md#large-matrix-profile) checks
  lattice equality across layouts and thread counts before measuring.
  `operators_tests` checks partial panels against FP64, paired rows of dots
  against the original lane order and strided batch packing with broadcast.
  The [elementwise profile](operators.md#elementwise-profile) compares
  parallel add with ordinary add and separates storage costs from computation.
  The large elementwise test checks allocations on both sides of the
  block threshold, partial rows, broadcast, transposes and signed zero.
  The multiple-chunk test wraps `Tasks.width` in the test package. With
  the pinned compiler, `par_for_chunks_mut` samples width only for more
  than one chunk. Check all eight operations at 2, 3 and 8 workers.
  This proves task dispatch, without promising simultaneous execution
  on different cores. Measure [thresholds](operators.md#dispatch-thresholds)
  with the uninstrumented release build.
- [gpt-benchmark.ps1](../verify/gpt-benchmark.ps1) records [heap counters
  by stage](composable-gpt.md#measuring) alongside the update windows, and times both trainers
  with the rows split into 8 task groups after comparing the first split gradient with one tape.
  `tape_custom_tests` observes positive zero and one edit in the receiving
  rule. `optimizers_tests` checks that a late overflow preserves the whole set.
  Save and reload checks include edited configurations and the per-entry
  AdamW step limit, both frozen and trainable.
- The optional [specialized trainer diagnostic](pytorch-comparison.md#specialized-trainer-diagnostic)
  rotates three release builds across one-thread and default-thread cases.
  It compares gradient and scalar file hashes within each setting.

## Verification record

### Regression cases added after the operator profiles

| Area | Counterexample and check |
| --- | --- |
| CPU products | `operators_tests` compares compact packing and repeated columns to ordinary storage. A zero stride need not expand to a full matrix. |
| CPU tape and layers | `tape_tests` and `tape_custom_tests` check replaced sets during forward. `tape_ops_tests` and `layers_tests` cover extreme finite quotient gradients and losses. |
| Composed GPT | `gpt_tape_tests` rejects incompatible QKV projections and invalid configurations, checks loss rounding and restores the original tape after a refused call. |
| Worker replay | `decode.ps1` preserves prefill on rejected restore. `batches.ps1` switches a materialized teacher. `worker-boundaries.ps1` covers teacher shapes and exhausted steps. |
| Streaming and checkpoints | `stream.ps1` rejects invalid reply types and missing losses. `training_tests` exercises the resume ceiling and unchanged sampler on an invalid sampled token. |
| Comparison | `pytorch-comparison-tests.ps1` uses the optional reference environment and a local smoke folder. It covers nonfinite gradients, thread counts, run identity and completion, including a dirty measured record. |

The combined tree at `1fa3927` passed 206 Blood tests, 73 compatibility rows,
188 CUDA tensor cases on one RTX 3090 and all 30 legacy checkpoint comparisons.
The integrated inspection check covers averaged ablation, folded projection
exports and unchanged CPU replay. [CPU CI](https://github.com/tribaxat/blood-torch/actions/runs/52536189074)
also passed on that revision. CUDA checks ran locally.

### Earlier coverage assessment

Checked 29 December 2026 on Windows x64 against `1c0a091` and the added tests.
These results apply to this revision and one RTX 3090. Record new results
when the affected behavior changes.

| Result | Evidence |
| --- | --- |
| Passed after the fix | [profile-replay.ps1](../verify/profile-replay.ps1) checks the [CPU profiling refusal](refactoring-assessment.md#cpu-profiling-refusal) against an uninterrupted run, including both snapshots and the next loss. |
| Passed after refactoring | Both writers agreed on all six formats. Interrupting a large save preserved the previous 535,154,368-byte checkpoint. The combined adapter test covered both load orders, clearing, raw logits and separate exports. |
| Passed | Fresh Blood runs went from 188 to 195 passing tests, retaining all original names. The CLI, adapters, inspection and worker boundary checks passed. |
| Passed | CPU workflow checks including the 73 compatibility rows, CLI smoke, CPU worker, snapshots, small ladder and archived baseline. The v0.4.0 recheck found zero mismatches in 30 comparisons after rebuilding both binaries. |
| Passed | CUDA trainer and library, worker checks with `-Gpu` except ladder, cached decoding and all 180 CUDA tensor cases. A one-step GPU checkpoint reloaded with the same validation score on CPU. |
| Passed | Local examples and the package consumer and examples at the pushed base revision. The archive check covered the committed base only. |
| Passed | LibTorch CPU parity for all three presets. The 68-case PyTorch smoke run passed 380 initial correctness checks, completed its single round and generated a report. |
| Detected faults | In disposable copies, omitting either the translation history reset or the suffix odds reset broke the corresponding test. Excluding the maximum valid FP16 scale broke the precision test. |

### Limited or unverified

- Only fixture preparation ran for `pilot.ps1`. The operator, GPT and CUDA
  tensor benchmark programs were type-checked in isolated packages.
  `matched.py` and `python_gpu.py` reached their CLI help. The optional
  `torch_gpu.cpp` comparator built and refused missing arguments.
- Full timing protocols were excluded. These include baseline, workers,
  matched and standalone benchmarks, the three benchmark programs above,
  and the attention, precision and accumulation benchmarks. The full pilot,
  large GPU ladder, fresh tool installation and release-tag installation
  were also outside this run.
- `lora.ps1` at GPT-2 small: the merged model is 9.2e-6 from a float64 forward of the adapted model and the adapter forward 7.28e-4, with the held-out loss within 6.6e-6 between them. The first bound (adapter 6.67e-4) failed by 9 percent and stays in the record. The second bound, derived after that run and before the next with a term for attention scores and softmax, is 1.24e-2 for the adapter forward and 1.27e-2 for the merged model, and both pass; it is loose and its assumptions are listed in the [guide](lora.md#the-second-bound-derived-after-the-failed-run-and-before-the-next-one). The unit tests hold 2e-5 on the tiny model. The rule of the fixture is a bigram over 16 symbols, which shows that the adapter learns it, not that it generalizes to another rule.
- The synthetic BTP1 case checks positions and refusal on a tiny model. BTP2 has no file from a real converted model yet: its importer is glyphraft#18, so only generated weights were loaded, and no forward pass was run over the XL file.
  It does not establish compatibility with every converted model. Published
  GPT-2 small was [compared once with Hugging Face](release-0.6.2.md#check-against-published-gpt-2)
  for v0.6.2, outside the checks listed here. Concurrent
  save races, physical device loss and other GPU
  architectures need separate tests before changes to those paths.

When adding an operation, update its row and test the success and failure
paths. If a check is unavailable or failing, keep that limitation visible
and hold refactoring of the affected behavior.
