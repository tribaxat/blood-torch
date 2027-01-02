# Verification guide

Applies to `verify/`. Follow the [root guide](../AGENTS.md). Build the CLI and CPU worker first. Most scripts need PowerShell 7.4 and write to a new folder in `runs/`.

## Pick a check

Select by the behavior you changed. The [coverage map](../docs/test-coverage.md) has inputs and gaps.

- "Needs" lists what a script requires beyond the CLI and CPU worker builds. "None" means nothing more.
- "In CI" says whether the [CPU workflow](../.github/workflows/cpu.yml) runs it.
- A script marked with * also accepts `-Gpu` after the CUDA builds.

### Checks that run in CI

| Changed behavior | Script | Needs | In CI |
| --- | --- | --- | --- |
| Save, restore and replay | `resume.ps1` | None. | Yes. |
| Space reservation of every save, and `runtime/snapshot_file_tests.blood` | `snapshots.ps1`* | None. | Yes. |
| CLI or worker configuration | `config.ps1`* | None. | Yes. |
| Tensor and tape ownership, aliasing and index traps | `tensor.ps1` | None. | Yes. |
| Optimizer and schedule state in a new process | `optimizers.ps1` | None. | Yes. |
| Parameter files and the public API from another package | `classifier.ps1` | None. | Yes. |
| A custom operator and layer from another package | `custom-layer.ps1` | None. | Yes. |
| Operator and dtype rules of the [compatibility matrix](../docs/compatibility.md) | `compatibility.ps1` | None. | Yes. |
| Vocabulary or BPE | `vocabulary.ps1`* | None. | Yes. |
| Memory accounting and refusals | `memory.ps1`* | None. | Yes. |
| Rows, context and scoring | `batches.ps1`* | None. | Yes. |
| Precision settings | `precision.ps1`* | None. | Yes. |
| Long contexts | `attention.ps1`* | None. | Yes. |
| Gradient accumulation | `accumulation.ps1`* | None. | Yes. |
| Accumulation into the single gradient buffer | `accumulate_in_place.ps1`* | `-Gpu` needs the CUDA builds, the GPU alone and `-Before <previous cuda worker>`. | Yes, the planner part only. |
| Streamed documents | `stream.ps1`* | None. | Yes. |
| Scale runner | `ladder.ps1`* | `-Gpu` starts the actual large runs. | Yes. |
| Archived baseline | `test-baseline.ps1` | None. | Yes. |
| Tracked files, links and a clean build | `candidate.ps1`* | It tests the committed `HEAD` only. | Yes. |
| External package use | `consumer.ps1 -Revision <sha>` | A pushed revision. | Yes, on branch pushes to the main repository and on version tags. |
| Both examples from new projects | `examples.ps1 -Revision <sha>` | A pushed revision, or `-Local` before a push. | Yes, on pushes to the main repository. |
| Opening reply fields and reported limits | `worker_handshake.ps1`* | None. | Yes. |
| Optional `device` of the opening request, its refusals and `requested` in the reply | `worker_device.ps1`* | `-Gpu` needs the CUDA worker and the GPU. | Yes, the CPU part only. |
| CPU `generate` with the key and value cache against uncached `logits` | `decode_cpu.ps1` | `-Reference <older worker>` for seeded sampling. | Yes. |
| Paired image and text inputs: pinned fixture hashes and refusals | `vision_inputs.ps1` | No worker. | Yes. |
| Patch embedding: pinned digests, counts and refusals | `vision_patches.ps1` | No worker. | Yes. |
| BTP2 frozen base file and the two BTP2 test files ([guide](../docs/btp2.md#check)) | `btp2.ps1` | `-Xl` writes and deletes a 6.23 GB file. It needs 7 GB of disk, 9 GB of memory, the bigmem lock and the machine alone. | Yes. |
| Model ceiling of 1,400,000,000 parameters ([guide](../docs/memory.md#model-ceiling)) | `model_ceiling.ps1`* | The root build. `-Gpu` also needs `gpu/build.ps1`, `runtime/build.ps1 -Gpu` and the GPU alone, with no other GPU job running. | Yes, the CPU part only. |

### Local checks, mostly outside CI

Run these after the CLI and worker builds.

| Changed behavior | Script | Needs | In CI |
| --- | --- | --- | --- |
| Default CUDA graphs of two revisions and one ordinary step on each | `default_identity.ps1 -Before <checkout>` | Both checkouts built and the GPU alone. | No. |
| Training arguments, file creation, evaluation and scoring | `cli.ps1` | None. | No. |
| Rank-four, recall and translation readouts | `adapters.ps1` | None. | No. |
| Recompute refusal on CPU, and with `-Gpu` recompute against the default graph on CUDA | `recompute.ps1`* | `-Gpu` needs the CUDA builds and the GPU. | No. |
| Step time of `24x512` with and without recompute ([record](../benchmarks/recompute-cost-131/README.md)) | `recompute_timing.ps1` | `runtime/build.ps1 -Gpu` and an idle GPU. `-Smoke` is never evidence. | No. |
| Reading, ablation, xray, quiz, projection and suffix index, including [moving averages](../runtime/README.md#batch-geometry) | `inspection.ps1` | None. | No. |
| Worker errors, masked retries, generation, frozen models and their tokenizer | `worker-boundaries.ps1` | None. | No. |
| Typed refusals that keep the worker and its state alive | `worker_errors.ps1` | None. | No. |
| CPU profiling refusal and exact sampler replay | `profile-replay.ps1` | None. | No. |
| A frozen GPT-2 on the tape at 128 and 1024 positions ([guide](../docs/gpt2-tape.md)) | `gpt2_tape.ps1` | About 4 GB of memory, so run it alone. `-Small` checks only the script. | No. |
| LoRA adapters over the frozen GPT-2 ([guide](../docs/lora.md)) | `lora.ps1` | About 4 GB of memory, so run it alone. `-Small` checks only the script. | No. |
| Library and streamed [snapshot writers](../docs/snapshots.md#verification) | `snapshot-writers.ps1` | None. | No. |
| A large continuation file ([guide](../docs/snapshots.md#verification)) | `snapshot_large.ps1` | 43 GB of free disk, 26 GB of free memory, the bigmem lock and the machine alone. | No. |
| CUDA tensors ([guide](../docs/cuda-tensors.md#check)) | `cuda-tensors.ps1` | An NVIDIA GPU, alone. It checks the case count and zero live bytes at close. | No. |
| Backend contract and its CPU and CUDA adapters ([guide](../docs/backend.md#check)) | `backend.ps1` | `-Gpu` runs the CUDA cases alone on an idle GPU. | No. |
| Conformance of a backend candidate with the CPU reference ([guide](../docs/conformance.md#check)) | `conformance.ps1` | `-Gpu` runs the CUDA measures alone on an idle GPU. It exits with an error by design: 20 BF16 and FP16 counterexamples fail ([record](../docs/conformance.md#hardware-record-of-the-second-derivation)). | No. |
| Root scratch exclusion and invalid UTF-8 in an archive | `build-inputs.ps1` | Git and the pinned compiler, then `candidate.ps1` after a commit. | No. |
| Licences, notices and DLLs of the two workers against the [inventory](../docs/worker-notices.md) | `worker_notices.ps1` | It builds both workers. It needs the CUDA 13 DLLs, or `-CpuOnly`. | No. |
| Corpus record, manifest hashes and decontamination on synthetic text ([guide](../corpus/AGENTS.md)) | `corpus_record.ps1` | No build. | No. |
| Planner boundary tests, and with `-Gpu` a [20 GiB workspace](../docs/large-workspace.md) checked against FP64 | `large_workspace.ps1`* | `-Gpu` needs 22 GiB of free VRAM and the GPU alone. | No, but `build.ps1` runs the planner tests. |

### Measurements and comparisons

Run these alone, and read the script and its protocol first. The [table is in the coverage map](../docs/test-coverage.md#measurements-and-comparisons). It lists each script, what it needs and that CI does not run it.

After changing `worker-fixture.ps1`, run every script that dot-sources it: `adapters.ps1`, `btp2.ps1`, `inspection.ps1`, `profile-replay.ps1`, `resume.ps1`, `snapshot-writers.ps1`, `worker-boundaries.ps1` and `worker_errors.ps1`. Check `resume.ps1 -PassThru` as well because the baseline runner records its output.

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
