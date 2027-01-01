# Verification guide

Applies to `verify/`. Follow the [root guide](../AGENTS.md). Build the CLI and CPU worker first. Most scripts need PowerShell 7.4 and write to a new folder in `runs/`.

## Pick a check

These run in CI on CPU. Those marked with * also accept `-Gpu` after the CUDA builds.

| Changed behavior | Script |
| --- | --- |
| Save, restore and replay, and the space reservation of every save (`snapshots.ps1` runs `runtime/snapshot_file_tests.blood`) | `resume.ps1`, `snapshots.ps1`* |
| CLI or worker configuration | `config.ps1`* |
| Tensor and tape ownership, aliasing and index traps | `tensor.ps1` |
| Optimizer and schedule state in a new process | `optimizers.ps1` |
| Parameter files and the public API from another package | `classifier.ps1` |
| A custom operator and layer from another package | `custom-layer.ps1` |
| Vocabulary or BPE | `vocabulary.ps1`* |
| Memory accounting and refusals | `memory.ps1`* |
| Rows, context and scoring | `batches.ps1`* |
| Precision settings | `precision.ps1`* |
| Long contexts | `attention.ps1`* |
| Gradient accumulation | `accumulation.ps1`* |
| Streamed documents | `stream.ps1`* |
| Scale runner | `ladder.ps1`*, where `-Gpu` starts the actual large runs |
| Archived baseline | `test-baseline.ps1` |
| Tracked files, links and a clean build | `candidate.ps1`*, which tests the committed `HEAD` only |
| External package use | `consumer.ps1 -Revision <sha>`, which needs a pushed revision |
| Both examples from new projects | `examples.ps1 -Revision <sha>`, which CI runs on pushes, or `-Local` before a push |
| Operator and dtype rules of the [compatibility matrix](../docs/compatibility.md) | `compatibility.ps1` |
| Accumulation into the single gradient buffer: plan bytes, eight micro-batches against one batch, refusal of each overwriting write (CI runs only a Blood test of the counter with hand-written calls. Detection on a real graph needs `-Gpu`) | `accumulate_in_place.ps1`*, whose planner part needs the CPU worker build and runs in CI. `-Gpu` needs the CUDA builds and the GPU alone and takes `-Before <previous cuda worker>` |
| Default graphs of two revisions, module by module, and one ordinary step on each (outside CI, GPU alone, needs both checkouts built) | `default_identity.ps1 -Before <checkout>` |
| Opening reply fields and reported limits | `worker_handshake.ps1`*, which needs the CPU worker build |
| Optional `device` of the opening request, its refusals and `requested` in the reply | `worker_device.ps1`*, which needs the CPU worker build and runs in CI. `-Gpu` needs the CUDA worker and the GPU |
| CPU `generate` with the key and value cache against uncached `logits`, with `-Reference <older worker>` for seeded sampling | `decode_cpu.ps1` |
| Paired image and text inputs: pinned fixture hashes and refusals from an outside package | `vision_inputs.ps1`, which needs no worker and runs in CI |
| Patch embedding: pinned digests of the reference scene and its patches, counts, and refusals of sizes and shapes that leave parameters unchanged, from an outside package | `vision_patches.ps1`, which needs no worker and runs in CI |
| BTP2 frozen base file: bounded chunked load, typed refusals and the CPU worker ([guide](../docs/btp2.md)) | `btp2.ps1`, which needs the CPU worker build and runs in CI. It also runs `btp2_tests.blood` and `runtime/btp2_file_tests.blood`, and checks that the root package needs no file access when installed by Git URL with only the Scheduler grant. `-Xl` generates the 6.23 GB GPT-2 XL shape file (7 GB disk, 9 GB memory, bigmem lock, alone) and deletes it |

Run these CPU checks locally after the CLI and worker builds. They are outside CI.
See the [coverage map](../docs/test-coverage.md) for inputs, expectations and remaining gaps.

| Changed behavior | Script |
| --- | --- |
| Training arguments, file creation, evaluation and scoring | `cli.ps1` |
| Rank-four, recall and translation readouts | `adapters.ps1` |
| Recompute refusal on CPU, plan, gradients and next loss against the default graph on CUDA, also with learned memory and accumulation (`-Gpu`, outside CI) | `recompute.ps1` |
| Model ceiling of 1,400,000,000 parameters: planner tests at each boundary, CPU plans of the three candidate shapes, the plan below the former ceiling against v0.6.2, and with `-Gpu` plan against allocation at the full shape (no device), on downscaled graphs (device) and the worker's refusal with its shortfall (GPU alone, under the GPU lock). CI runs the CPU part; its Blood tests also run in `build.ps1` | `model_ceiling.ps1`, which needs the root build; `-Gpu` also needs `gpu/build.ps1` and `runtime/build.ps1 -Gpu` |
| Step time of `24x512` with and without recompute on the RTX 3090 (alone; `-Smoke` is never evidence), [record](../benchmarks/recompute-cost-131/README.md) | `recompute_timing.ps1` |
| Reading, ablation, xray, quiz, projection and suffix index, including [moving averages](../runtime/README.md#batch-geometry) | `inspection.ps1` |
| Worker errors, masked retries, generation, frozen models and their tokenizer | `worker-boundaries.ps1` |
| Typed refusals that keep the worker and its state alive | `worker_errors.ps1` |
| CPU profiling refusal and exact sampler replay | `profile-replay.ps1` |
| A frozen GPT-2 on the tape at 128 and 1024 positions ([guide](../docs/gpt2-tape.md)) | `gpt2_tape.ps1` runs GPT-2 small with generated weights and peaks near 4 GB of memory, so run it alone; `-Small` checks only the script |
| LoRA adapters over the frozen GPT-2 ([guide](../docs/lora.md)): held-out loss, base hash after each operation, unloading, merged and adapter-only reload, refusals and resume in new processes | `lora.ps1` runs GPT-2 small with generated weights in three processes and peaks near 4 GB of memory, so run it alone; `-Small` checks only the script |
| Library and streamed [snapshot writers](../docs/snapshots.md#verification) | `snapshot-writers.ps1` |
| A large continuation file: a `24x2048` model (19,346,063,428 bytes) saved, reloaded in a new process and saved again byte-identically, with the logits and the [memory bounds](../docs/snapshots.md#verification) stated before the first run | `snapshot_large.ps1`, which needs the CPU worker build, about 43 GB of free disk and 26 GB of free memory; hold the bigmem lock and run it alone |
| Backend contract and its CPU and CUDA adapters, see the [backend contract](../docs/backend.md#check) | `backend.ps1`, and with `-Gpu` the CUDA cases alone on an idle GPU |
| Conformance of a backend candidate with the CPU reference, see [conformance](../docs/conformance.md#check) | `conformance.ps1`, and with `-Gpu` the CUDA measures for FP32, BF16 and FP16 alone on an idle GPU ([hardware record](../benchmarks/conformance-55-update/README.md): every measure passes for FP32, BF16 and FP16, 20 counterexamples of BF16 and FP16 do not refuse and fail, so the script exits with an error; the [first record](../benchmarks/conformance-55/README.md) is superseded) |
| Root scratch exclusion and invalid UTF-8 in an archive | `build-inputs.ps1` with Git and the pinned compiler, then `candidate.ps1` after commit |
| Licences, notices and DLLs of the two workers against the [inventory](../docs/worker-notices.md) | `worker_notices.ps1`, which builds both workers and needs the CUDA 13 DLLs, or `-CpuOnly` |
| Corpus record, manifest hashes and the decontamination method on synthetic text (needs no build); with `-Shards <folder>` also the hashes of the approved downloads, and with `-Benchmarks <folder>` those of the benchmark files (not checked otherwise) | `corpus_record.ps1`; the counts themselves come from the record-only `corpus_counts.py` (Python with pyarrow, not a CI check) |

After changing `worker-fixture.ps1`, run all five worker checks above, `worker_errors.ps1` and
`resume.ps1`. Check `resume.ps1 -PassThru` as well because the baseline
runner records its output.

`large_workspace.ps1` runs the planner boundary tests on the CPU, which `build.ps1` also runs. With `-Gpu` it loads, captures and replays a [20 GiB workspace](../docs/large-workspace.md) on the GPU and checks the gradient norm against FP64. Run that part alone, with 22 GiB free VRAM. CI has no GPU and does not run the script.

CI does not run `accumulation-benchmark.ps1`, `attention-benchmark.ps1`, `baseline.ps1`, `benchmark.ps1`, `check-baseline.ps1`, `cuda-tensors.ps1`, `cuda-tensors-benchmark.ps1`, `decode.ps1`, `gemm_bench.ps1`, `gpt-benchmark.ps1`, `gpt2_tape.ps1`, `lora.ps1`, `matched.ps1`, `operators-benchmark.ps1`, `parity.ps1`, `pilot.ps1`, `precision-benchmark.ps1`, `pytorch-comparison.ps1`, `pytorch-comparison-report.ps1`, `recompute_timing.ps1`, `snapshot_large.ps1`, `v040-checkpoints.ps1`, `vulkan-benchmark.ps1` or `workers.ps1`. Most of them measure speed or need a GPU. Read the script and its protocol before starting one. `v040-checkpoints.ps1` builds the v0.4.0 tag in a scratch worktree below `runs/`, so the tag must exist locally. `pytorch-comparison.ps1` follows the [PyTorch comparison protocol](../docs/pytorch-comparison.md), needs the optional PyTorch environment, and its `-Smoke` run is never evidence. `pytorch-comparison-report.ps1` makes the table from its run folder.

## Rules

- Run timing scripts alone, with no concurrent builds or checks. Follow the [benchmark guide](../benchmarks/AGENTS.md) for driver refusals.
- Run [operator-profile.ps1](operator-profile.ps1) locally for the [matrix](../docs/operators.md#large-matrix-profile) or [elementwise](../docs/operators.md#elementwise-profile) profile. It builds the fixture and library together in a new directory under `runs/`.
- Use `-Suite thresholds` with that driver for the [release dispatch measurements](../docs/operators.md#dispatch-thresholds). Leave the production thresholds intact during a run.
- Run [specialized-comparison.ps1](specialized-comparison.ps1) alone for the [three-revision CPU diagnostic](../docs/pytorch-comparison.md#specialized-trainer-diagnostic). Use a clean checkout at `e0148d3` with both historical commits locally. Later training validation changes intentionally fail the identical-source guard.
- For changes to the [comparison plan](pytorch-comparison-plan.ps1), driver or report, run the [smoke checks](../docs/pytorch-comparison.md#smoke-checks) locally. Run `pytorch-comparison-tests.ps1 -Run <smoke-folder>` after the driver exits. Keep the original records intact.
- The comparison negative tests need the optional PyTorch reference environment to check the gradient validator on CPU. Keep `info.csv` with the run for independent thread validation.
- Run [cuda-tensors.ps1](cuda-tensors.ps1) alone on the GPU. Its [cache fixture](cuda-cache.blood.txt) belongs only in this staged check. Keep the exact case count and the zero-live-byte summary in sync with the [CUDA guide](../docs/cuda-tensors.md#check).
- Run [gemm_bench.ps1](gemm_bench.ps1) alone on the GPU for the [BF16 matrix product timing](../docs/gemm-bench.md). `gemm_bench.ps1 -SelfTest` needs no GPU and checks that a record without the driver, the clocks or the raw rows is rejected. `-Smoke` is never evidence.
- Select checks by affected behavior, including callers of shared helpers. Document changes to inputs, expected failures and supported flags in the [coverage map](../docs/test-coverage.md) and applicable protocol.
- Exercise a rejection with a single invalid input and a valid control. Verify the specific error, exit status and any required unchanged state. A crash cannot establish a typed refusal.
- Python and C++ files here are optional references. No required check may depend on them.
- After changing the letter and number ranges in `tokenizer.blood`, run `python -I verify/categories.py check` with Python 3.14, which has the same Unicode version.
- A script must fail on a missing reply, a wrong reply count or a nonzero exit code. Check `$LASTEXITCODE` after native commands.
- Use synthetic input and a unique output path. Never write into `benchmarks/` from a check.
- Keep thresholds and fixed inputs. `baseline-v1.json` is a frozen protocol, so a new workload needs a new protocol file.
- Add a new CPU check to the [workflow](../.github/workflows/cpu.yml) only after the owner agrees.
