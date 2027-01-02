# Documentation index

Start with the [project README](../README.md) for installation and the [project profile](stack.md) for the layout and commands.

## Using BloodTorch

| Read | When you |
| --- | --- |
| [Library guide](library.md) | Call BloodTorch from a Blood program or need the BT01 layout |
| [Tensors](tensor.md) | Allocate, reshape, slice, broadcast, copy or release CPU tensors (0.5.0) |
| [Operators](operators.md) | Add, multiply, reduce or matrix-multiply CPU tensors (0.5.0) |
| [Autograd](autograd.md) | Record operations and compute gradients (0.5.0) |
| [Parameters](parameters.md) | Name, find and share trainable tensors (0.5.0) |
| [Paired inputs](paired-inputs.md) | Give a host normalized pixels with text, a target mask and a stable example identity, or split such examples by scene |
| [Patch embedding](patch-embedding.md) | Turn an image into one embedding per patch with learned row and column positions, and check its gradients |
| [Layers](layers.md) | Build a model from layers and compute its loss (0.5.0) |
| [CUDA tensors](cuda-tensors.md) | Keep tensors on the GPU and run backward there (0.5.0) |
| [Backend contract](backend.md) | Open the CPU or CUDA adapter by explicit device request, see where each operation ran and what a refusal leaves behind ([#54](https://github.com/tribaxat/blood-torch/issues/54)) |
| [Conformance suite](conformance.md) | Check that a CPU or CUDA candidate gives the same loss, gradient, clip, moments, replay and reloaded state on a pinned fixture with answer masks, repeated inputs and padding ([#55](https://github.com/tribaxat/blood-torch/issues/55)) |
| [Vulkan backend](vulkan.md) | Check the Vulkan kernels and training update that are to bring GPU training to AMD, Intel and Apple, or time the matrix product ([#107](https://github.com/tribaxat/blood-torch/issues/107)) |
| [Composable GPT](composable-gpt.md) | Build the GPT from public layers or compare it with the specialized trainer (0.5.0) |
| [Frozen GPT-2 on the tape](gpt2-tape.md) | Run a GPT-2-shaped model with absolute positions on the CPU tape with a frozen backbone and train an adapter over it ([#141](https://github.com/tribaxat/blood-torch/issues/141)) |
| [LoRA adapters](lora.md) | Train, save, resume, merge and reload a low-rank adapter over the frozen GPT-2 on the CPU, with the adapter file layout and its refusals ([#41](https://github.com/tribaxat/blood-torch/issues/41)) |
| [BTP2 frozen base](btp2.md) | Write, load by path in bounded memory and identify a frozen GPT-2 base of several GB, and the refusals of a bad file ([#142](https://github.com/tribaxat/blood-torch/issues/142)) |
| [Qwen3-4B descriptor](qwen3.md) | Write an importer or runtime for the dense Qwen3-4B text model: tensor names, shapes, conventions, refusals and a tiny generated reference. No such model runs yet ([#155](https://github.com/tribaxat/blood-torch/issues/155)) |
| [Grouped-query attention](grouped-attention.md) | Compute causal attention with fewer key and value heads than query heads and the pinned Qwen3 rotary layout, forward and backward, on a whole sequence or an offset window ([#157](https://github.com/tribaxat/blood-torch/issues/157)) |
| [Qwen3 norm and feed-forward](qwen3-layers.md) | Compute the RMS norms, the per-head query and key norms and the gated SiLU feed-forward of a dense Qwen3 block with its residual, forward and backward ([#156](https://github.com/tribaxat/blood-torch/issues/156)) |
| [Classifier](classifier.md) | Train, save and reload a non-GPT model from its own package (0.5.0) |
| [Compatibility matrix](compatibility.md) | Check which operators, dtypes and devices the v0.5 tensor API supports, its numerical limits and what it refuses (0.5.0) |
| [Composable GPT example](composable-gpt.md#running-it-from-your-own-project) | Run the GPT and classifier examples from independent projects with `verify/examples.ps1` (0.5.0) |
| [Extending](extending.md) | Add your own layer, backward rule and device declaration, or see which operators a convolutional or policy model still needs (0.5.0) |
| [Optimizers](optimizers.md) | Update named parameters, schedule the rate and save the state (0.5.0) |
| [Worker guide](../runtime/README.md) | Control training through JSON lines or [inspect a loaded predictor](../runtime/README.md#predictor-descriptor) |
| [Reference fixtures](reference-fixtures.md) | Check another runtime against exact token IDs, logits and greedy continuations ([#153](https://github.com/tribaxat/blood-torch/issues/153)) |
| [Portable preset](portable-preset.md) | Train the fixed 2 × 64, 257-ID rotary target for a converter, export BT03 or BTR3, and read its refusals for unsupported graphs ([#154](https://github.com/tribaxat/blood-torch/issues/154)) |
| [Worker notices](worker-notices.md) | List the licences, notices and DLLs a host must know before it ships a worker ([#150](https://github.com/tribaxat/blood-torch/issues/150)) |
| [Configuration](configuration.md) | Choose a model shape or look up historical settings |
| [Memory](memory.md) | Estimate or limit memory before training |
| [Snapshots](snapshots.md) | Save, resume or change a model file format |
| [Release 0.6.2](release-0.6.2.md) | Upgrade from v0.6.1, above all if you use an imported GPT-2 model with text that is not plain ASCII |
| [Release 0.6.1](release-0.6.1.md) | Upgrade from v0.6.0 and score held-out text on the GPU while training |
| [Release 0.6.0](release-0.6.0.md) | Upgrade from v0.5.0 and review CPU and CUDA performance, replay and API changes |
| [Release 0.5.0](release-0.5.0.md) | Upgrade from v0.4.0, check tested combinations or read the v0.4.0 file recheck |
| [Release 0.4.0](release-0.4.0.md) | Migrate from v0.3.1 or check tested combinations |

## Training features

| Read | When you |
| --- | --- |
| [Accumulation](accumulation.md) | Need an effective batch larger than one chunk, or read the [in-place accumulation record](../benchmarks/accumulate-in-place-132/README.md) (default graphs identical, CUDA parity) |
| [Streaming](stream.md) | Train on documents from disk with a resumable cursor |
| [Attention](attention.md) | Use contexts above 512 |
| [Precision](precision.md) | Use BF16 or FP16 on CUDA |
| [Decoding](decode.md) | Score or generate on CUDA |

## Measurement protocols

| Read | When you |
| --- | --- |
| [Baseline](baseline.md) | Check a change for correctness or speed regressions |
| [Pilot](pilot.md) | Repeat the 10M-class run |
| [Ladder](ladder.md) | Repeat the 32M, 64M and 125M-class runs |
| [Matched comparison](matched.md) | Compare a worker with PyTorch at equal quality |
| [PyTorch comparison](pytorch-comparison.md) | Repeat CPU and CUDA workloads and read the [two v4 runs at 714ffee](../benchmarks/pytorch-comparison-v4-99/README.md) with the composed GPT split into task groups, the [two v3 runs at d5e579f](../benchmarks/pytorch-comparison-91-101/README.md) or the v0.5.0 baseline |
| [Large workspace](large-workspace.md) | Repeat the 20 GiB CUDA load, capture and gradient-norm check, or read the planner limits at 2^32 |
| [Vulkan timing](vulkan.md#timing-protocol) | Time the Vulkan matrix product, alone or against PyTorch |
| [BF16 matrix product timing](gemm-bench.md) | Time `cublasGemmEx` with BF16 against `cublasSgemm` at 1B shapes ([#135](https://github.com/tribaxat/blood-torch/issues/135)). [Record](../benchmarks/gemm/README.md) |
| [Recompute step time](../benchmarks/recompute-cost-131/README.md) | Time the CUDA step at 24x512 with and without recompute with `verify/recompute_timing.ps1` ([#131](https://github.com/tribaxat/blood-torch/issues/131)). Recompute took 1.322 times the device time of the plain step |
| [Default graph identity of recompute](../benchmarks/default-identity-131/README.md) | See the 36 generated files of the 18 default graphs of v0.6.2 and this release compared byte for byte with `verify/default_identity.ps1` ([#131](https://github.com/tribaxat/blood-torch/issues/131)) |
| [Large continuation file](../benchmarks/snapshot-large-134/README.md) | Write, reload and write again a 19,346,063,428-byte `24x2048` file on the CPU worker within stated memory bounds with `verify/snapshot_large.ps1` ([#134](https://github.com/tribaxat/blood-torch/issues/134)) |
| [GPU comparison](../GPU.md) | Set up CUDA or repeat the v0.2 comparison |

## Project

| Read | When you |
| --- | --- |
| [Ecosystem](ecosystem.md) | Decide which repository owns a piece of work |
| [Corpus record](../corpus/README.md) | Read which public corpus the 1B-token run uses, its terms, held-out split and cleaning ([#137](https://github.com/tribaxat/blood-torch/issues/137)) |
| [Contributing](../CONTRIBUTING.md) | Prepare a change |
| [Test coverage](test-coverage.md) | Find a behavior, its regression checks and verification limits |
| [Verification record](verification-record.md) | Read the dated regression cases, the earlier coverage assessment and what was limited or unverified |
| [Refactoring assessment](refactoring-assessment.md) | Decide which changes are worth making and what must pass first |
| [Agent guide](../AGENTS.md) and [project skills](ai-setup.md) | Review setup or code, maintain documentation, take a change to `main`, record a measurement, release, hand over, write a Vulkan kernel or find the cause of a failure |
| [Original setup plan](ai-setup-plan.md) | Check the history of the first agent guides |
