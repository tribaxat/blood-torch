# Changelog

## Unreleased

- [#97](https://github.com/tribaxat/blood-torch/issues/97) fixed a [CUDA tape](docs/cuda-tensors.md#gradients) cleanup error. A failed final cache eviction now reports `CudaCall.Free` before backward writes gradients, so retrying cannot add the same update twice. The [32 MiB host buffer limit](docs/memory.md#cuda-tensor-cache) now includes unused buffers from earlier graphs.
- [#104](https://github.com/tribaxat/blood-torch/issues/104) fixed [worker replay and inspection](runtime/README.md#batch-geometry). Refusing a CPU profiling request preserves the next automatic draw. With moving averages enabled, head ablation now affects the weights used for scoring and projection exports retain the trained update. Existing checkpoint formats and worker requests are unchanged.
- [#87](https://github.com/tribaxat/blood-torch/issues/87) cut allocations, host copies and gradient kernels on the CUDA path, with a bounded block cache (64 blocks, 32 MiB) freed on close. Each call still waits for its kernel, so errors are reported as before. The large forward and backward of the CUDA tensor model take 0.24 to 0.35 times as long as in 0.5.0, and the small ones are now faster than PyTorch ([before and after](benchmarks/pytorch-comparison-87-90/README.md)).
- [#88](https://github.com/tribaxat/blood-torch/issues/88) cut the overhead of the composed GPT without changing its API or its results. The attention of a layer, the GELU and the loss are one tape node each (`GradTape.custom`, file-private in `gpt_tape.blood`) with their own backward rules: attention visits only the earlier tokens of each query and keeps the lower triangle of the probabilities, and GELU and the loss keep what backward needs instead of computing it again. Attention values and gradients differ from the composition by a rounding (GELU and the loss keep their forward bits), and the bounds against the specialized trainer are unchanged ([guide](docs/composable-gpt.md#the-fused-nodes)).
- [#89](https://github.com/tribaxat/blood-torch/issues/89) added multithreaded CPU operators next to the single-thread ones: `add_parallel`, `sub_parallel`, `mul_parallel`, `div_parallel`, `sum_parallel`, `mean_parallel`, `max_parallel` and `matmul_parallel`, each with a worker count and `needs { std.tasks.Tasks }`. They give the same bits as the single-thread operators for every worker count and run on one thread below 65,536 units of work. The existing operators are unchanged. See [operators](docs/operators.md#multithreaded-variants) for the limits: a reduction to one result or a single matmul row stays on one thread, and large `add` and `mul` are bound by the allocation of the result.
- [#90](https://github.com/tribaxat/blood-torch/issues/90) added `add_into`, `sub_into`, `mul_into`, `div_into`, `sum_into`, `mean_into` and `max_into`, which write the result of an [operator](docs/operators.md#writing-into-a-result-you-own) into a tensor the caller owns, and `TensorError.OutputShape` for a result of the wrong shape. Results are bit-equal to the existing operators, which are unchanged. Reusing one result avoids the first-touch cost of a large new block: in one scratch program the `_into` form of `add` took 0.18 times as long as the allocating form on 256 x 1024 and 0.40 times on 4096 x 2048 (same build, not the official protocol).
- [#85](https://github.com/tribaxat/blood-torch/issues/85) routed every layout of `matmul` to a vector kernel. A `b` whose rows are not contiguous is copied into scratch first, and four rows of `b` are added per pass. A product of two transposed operands went from 398 ms to 23.4 ms on one thread for the large case, 1.07 times the plain layout, and `nn` and `tn` take 0.76 to 0.81 times as long ([before and after](benchmarks/pytorch-comparison-85-86/README.md)). `tt` rounds in a new order within the tested bounds; the other layouts keep their bits.
- [#86](https://github.com/tribaxat/blood-torch/issues/86) made the CPU operators cheaper per element without changing any result. Elementwise rows keep the choice of operation and the bounds checks out of the 8-lane loop. `sum` and `mean` add independent results side by side, over a contiguous last axis and in blocks of 64 columns over a leading axis. Every sum still adds in the same order, so the bits are the same. Sums take 0.20 to 0.31 times as long as in 0.5.0, small `add` and `mul` 0.84 to 0.92 times, and large ones are still bound by first writes to a new result ([before and after](benchmarks/pytorch-comparison-85-86/README.md)).
- [#84](https://github.com/tribaxat/blood-torch/issues/84) added a [comparison with PyTorch](docs/pytorch-comparison.md) on CPU and CUDA, with correctness checks before any timing, and recorded the [v0.5.0 baseline](benchmarks/pytorch-comparison-v0.5.0/README.md). BloodTorch 0.5.0 was faster in 2 of 96 comparisons, equal in 3 and slower in 91. The library is unchanged.

## [0.5.0](https://github.com/tribaxat/blood-torch/tree/v0.5.0) — 2026-12-29

[Migration and v0.4.0 file recheck](docs/release-0.5.0.md) · [CPU workflow results](https://github.com/tribaxat/blood-torch/actions/workflows/cpu.yml) · [Changes since v0.4.0](https://github.com/tribaxat/blood-torch/compare/v0.4.0...v0.5.0)

Reproduce on a clean Windows checkout after the [setup](README.md#quick-start): `./verify/candidate.ps1`, then `./verify/consumer.ps1 -Revision <sha>` for a pushed revision, and `./verify/v040-checkpoints.ps1` for the v0.4.0 file recheck. The release notes list the rest.

The GPT library, workers, command line and every file format that v0.4.0 wrote are unchanged. The entries below are additions.

- [#24](https://github.com/tribaxat/blood-torch/issues/24) added [CPU tensor storage](docs/tensor.md) with checked shapes, single ownership and compiler-checked read-only views. Only FP32 on the CPU can be allocated. Existing APIs and file formats are unchanged.
- [#25](https://github.com/tribaxat/blood-torch/issues/25) added [reshape, permute, transpose, slice and broadcast views](docs/tensor.md#views-slicing-and-broadcasting) that share storage, writable views and an explicit copy to contiguous storage. A writable view cannot be broadcast onto itself.
- [#27](https://github.com/tribaxat/blood-torch/issues/27) added an opt-in [reverse-mode tape](docs/autograd.md) with explicit gradient accumulation and reset. Backward refuses a parameter that changed after recording, before it writes any gradient.
- [#26](https://github.com/tribaxat/blood-torch/issues/26) added [tensor operators](docs/operators.md): broadcasting `add`, `sub`, `mul` and `div`, `sum`, `mean` and `max` over chosen axes, and batched `matmul` on contiguous and strided views. [Measurements](benchmarks/operators/README.md) compare them with plain loops. The specialized GPT kernels are unchanged.
- [#28](https://github.com/tribaxat/blood-torch/issues/28) made views, broadcasting arithmetic, reductions and `matmul` [differentiable on the tape](docs/autograd.md#arithmetic-reductions-and-matrix-products) and added `GradCheck`, a finite-difference gradient checker. Constants get no gradient.
- [#30](https://github.com/tribaxat/blood-torch/issues/30) added [stable parameter names](docs/parameters.md) and [SGD and AdamW optimizers](docs/optimizers.md) with clipping, decay, frozen entries and a step-based schedule. Their state is saved in a new versioned byte format. A refused update changes nothing.
- [#29](https://github.com/tribaxat/blood-torch/issues/29) added [layers and losses](docs/layers.md): linear, embedding and layer normalization layers with named parameters, ReLU, GELU and cross-entropy on integer labels. `ParamSet.load_from` refuses a set with other names or shapes and changes nothing.
- [#31](https://github.com/tribaxat/blood-torch/issues/31) added a [classifier example](docs/classifier.md) in its own package that trains, saves and reloads through the public API, and a versioned [byte format for named parameters](docs/parameters.md#saving-and-loading). All five declared seeds met the held-out criterion that was fixed before training.
- [#32](https://github.com/tribaxat/blood-torch/issues/32) composed the byte GPT from the tape, layers, `ParamSet` and `Optimizer` ([guide](docs/composable-gpt.md)). It matches the specialized trainer in logits, loss, gradients, moments and weights, under bounds fixed before the first comparison. Two tape operations were added, `softmax` and `rotary`. One update takes [1.40 to 1.60 times](benchmarks/composable-gpt/README.md) as long as with the specialized trainer.
- [#33](https://github.com/tribaxat/blood-torch/issues/33) added [CUDA tensors](docs/cuda-tensors.md). Values stay on the GPU, with add, multiply, sum and rank 2 products, and a `CudaTape` runs backward on the device. Unsupported requests are typed errors and never fall back to the CPU silently. On an RTX 3090 the device backward was about [8 times as fast](benchmarks/cuda-tensors/README.md) as the CPU tape at the large size and 3 times as slow at the small size.
- [#34](https://github.com/tribaxat/blood-torch/issues/34) added [a way to extend the library](docs/extending.md): GradTape.custom records an operator from another package with its own backward rule. The tape checks the shapes it returns, adds them into the parents that need them and leaves the gradients unchanged on a refusal. Devices declares where an operator runs, and CUDA refuses a custom operator with a typed error. An [example package](examples/custom-layer/main.blood) and a convolutional and a policy model mapped to missing operators are included.
- [#35](https://github.com/tribaxat/blood-torch/issues/35) added an [`examples/gpt`](docs/composable-gpt.md#running-it-from-your-own-project) package and `verify/examples.ps1`, which runs it and the classifier example from new projects that depend on a pushed revision (or a local copy), and checks the lock, the `Scheduler` grant, its refusal without the grant and a start with no CUDA library reachable. It also added the [operator and dtype compatibility matrix](docs/compatibility.md), checked on the CPU by `verify/compatibility.ps1`, and a [recheck of files written by v0.4.0](docs/release-0.5.0.md) with `verify/v040-checkpoints.ps1`. Both example checks and the matrix check run in CI.

## [0.4.0](https://github.com/tribaxat/blood-torch/tree/v0.4.0) — 2026-12-28

[Verification and migration](docs/release-0.4.0.md) · [Changes since v0.3.1](https://github.com/tribaxat/blood-torch/compare/v0.3.1...v0.4.0)

- [#4](https://github.com/tribaxat/blood-torch/issues/4) recorded a [reproducible v0.3.1 reference](docs/baseline.md), including raw timing windows, exact CPU replay and CUDA parity.
- [#5](https://github.com/tribaxat/blood-torch/issues/5) added validated `LAYERSxWIDTH` configurations and a CLI shape report. Preset counts, initialization and layout are unchanged.
- [#6](https://github.com/tribaxat/blood-torch/issues/6) added [FP32 memory plans](docs/memory.md), explicit tensor budgets and recoverable context refusals. Larger ladder entries are projections.
- [#7](https://github.com/tribaxat/blood-torch/issues/7) added opt-in [BT03 and BTR3 files](docs/snapshots.md) with bounded reads and staged writes. Existing preset files remain readable and byte-compatible. Versioned saves need a volume that supports hard links.
- [#8](https://github.com/tribaxat/blood-torch/issues/8) made worker batch rows configurable on CPU and CUDA. Evaluation, generation and teacher replay follow the active context. Defaults remain 16×128, 8×256 and 4×512. [Parity results](benchmarks/batches/README.md) cover five additional shapes.
- [#9](https://github.com/tribaxat/blood-torch/issues/9) added opt-in [masked gradient accumulation](docs/accumulation.md) with cancellation and one optimizer step per effective batch. [Measurements](benchmarks/accumulation/README.md) include the throughput cost of splitting a batch.
- [#10](https://github.com/tribaxat/blood-torch/issues/10) added a [bounded UTF-8 host stream](docs/stream.md) with deterministic ordering and a model-bound resume cursor.
- [#11](https://github.com/tribaxat/blood-torch/issues/11) verified the [9.95M single-GPU pilot](benchmarks/pilot/README.md) twice. A bounded CUDA gradient-norm reduction corrected a first-step parity failure on the larger model.
- [#12](https://github.com/tribaxat/blood-torch/issues/12) extended deterministic [BPE and FP32 output training](benchmarks/vocabulary/README.md) through 32,768 entries, with a 1 GiB limit per logits array.
- [#13](https://github.com/tribaxat/blood-torch/issues/13) added [tiled CUDA attention and CPU recomputation](docs/attention.md) through 4,096 positions. The measured memory reduction costs throughput. Auxiliary memory retains its original contexts.
- [#14](https://github.com/tribaxat/blood-torch/issues/14) added [experimental BF16 and FP16 block projections](docs/precision.md) with explicit Tensor Core dispatch checks. Both modes were slower on the measured small model. FP32 remains the default.
- [#15](https://github.com/tribaxat/blood-torch/issues/15) added opt-in [CUDA scoring and cached greedy decoding](docs/decode.md). The original CPU path remains the default.
- [#16](https://github.com/tribaxat/blood-torch/issues/16) qualified [three single-GPU FP32 training sizes](benchmarks/ladder/README.md) up to 123,253,600 parameters with a bounded restart and export test.
- [#17](https://github.com/tribaxat/blood-torch/issues/17) compared [fixed FP32 worker and PyTorch trials](benchmarks/matched/README.md) over three seeds with a predeclared held-out score.

## [0.3.1](https://github.com/tribaxat/blood-torch/compare/v0.3.0...v0.3.1) — 2026-12-28

- Corrected the [GitHub installation command](docs/library.md#install-from-github) to include `--caps Scheduler`. Blood 0.0.25 requires this grant for the parallel CPU routines, including when an application only uses the sequential example.
- Added a release check that installs the published tag into a new package and checks the example outside the repository workspace. The training implementation and checkpoint formats are unchanged from v0.3.0.

## [0.3.0](https://github.com/tribaxat/blood-torch/compare/v0.2.0...v0.3.0) — 2026-12-28

### Train on your own documents

- Keep a CPU or CUDA worker running and send newline-delimited JSON to train, score, sample or inspect the model. See the [working example](runtime/README.md#example).
- Learn up to 767 BPE merges over the byte vocabulary. Enable a causal memory head and select contexts of 128, 256 or 512 tokens. Each worker update predicts 2,048 targets.
- Fit readout adapters, use teacher targets and inspect individual attention heads. The CPU path can also read converted frozen GPT-2 weights.
- Call CUDA training directly from a Blood program. [Build the example](runtime/README.md#in-process-cuda-api) to test an update, download the optimizer state and replay the next step.

### Resume and compatibility

- Save model weights, AdamW moments, optimizer step and sampler state in BTR1. BTR2 also preserves a moving average for evaluation. Keep training documents and any external scheduler state separately.
- Existing BT01 byte checkpoints remain readable. BT02 can carry learned merges and the memory flag. Use a BTR snapshot for training continuation. [File formats and recovery](runtime/README.md#files-and-recovery)
- The CPU CLI now accepts an optional group count after the seed, for example `bloodtorch.exe train small 1000 model.bt 42 8`. It defaults to four groups. The CPU worker defaults to eight. Keep the same group count for reproducible CPU continuation.

### Performance and verification

- Added parallel CPU gradient accumulation and a [reproducible worker benchmark](runtime/README.md#worker-benchmark). Eight groups reached 64,760 targets/s on a Ryzen 7 5700X, compared with 16,172 for one group. An RTX 3090 reached 2,115,169 targets/s on the same short workload.
- Added tests for BPE, memory, adapters, gradient reduction, checkpoint restoration and moving averages. Windows CI now exercises CPU worker replay with BPE and memory.

## [0.2.0](https://github.com/tribaxat/blood-torch/releases/tag/v0.2.0) — 2026-12-28

- First public MIT release with a CPU library, a byte-level GPT trainer, a CUDA backend that generates PTX, a standalone example and BT01 inference checkpoints.
- Published the [RTX 3090 comparison with PyTorch and LibTorch](GPU.md), including trial data, hardware configuration and validation losses.
