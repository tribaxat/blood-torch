# BloodTorch v0.6.0 · Faster CPU training and tensor operations

29 December 2026 · [Changelog](../CHANGELOG.md) · [Changes since v0.5.0](https://github.com/tribaxat/blood-torch/compare/v0.5.0...v0.6.0)

## Since v0.5.0

- **Dedicated CPU trainer.** Reusing the existing matrix kernel for dense-layer gradients reduced four-layer step time by 27–30% in paired trials against the parent. At a fixed group count, the next CPU loss and full resume snapshot stayed byte-identical.
- **Tensors and autograd.** Parallel CPU operators and caller-supplied outputs are available alongside the original API. The composed GPT fuses attention, GELU and loss, and its optimizer uses fewer allocations. Fused attention can round differently within the existing numerical limits.
- **CUDA.** The tensor backend reuses up to 64 device blocks totaling 32 MiB per context. This change also covers cleanup errors, gradient shape and ownership checks, and sensitive sum reductions. Device calls still wait for completion.
- **Resuming and recovery.** A refused CPU profiling request or live restore leaves the worker state intact. Optimizer saves and streamed updates validate their inputs before committing state. Existing checkpoint formats remain readable.
- **Build and verification.** Scratch sources under `runs/` stay out of root discovery. The comparison now checks the full plan, rejects incomplete runs and records GPU activity and round variability.

## Upgrading

Pin the [library dependency](library.md#install-from-github) to `v0.6.0` and commit the updated lockfile.

Handle `TensorError.OutputShape { axis }` in exhaustive matches. Pass a distinct mutable destination to operations such as `out.add_into(a, b)`. Keep the Scheduler grant in external packages. The [compatibility guide](compatibility.md) covers types, limits and the scope of the CUDA backend.

If you last used the GitHub release v0.3.1, two source tags came between releases. [v0.4.0](https://github.com/tribaxat/blood-torch/blob/v0.4.0/docs/release-0.4.0.md) added configurable models, bounded streaming and larger-scale training. [v0.5.0](https://github.com/tribaxat/blood-torch/blob/v0.5.0/docs/release-0.5.0.md) added tensors, automatic differentiation, layers, optimizers and model examples.

## Measurements

On a Ryzen 7 5700X the dedicated four-layer CPU update took 54.77 and 52.97 ms, compared with 38.35 and 38.73 ms for eager PyTorch. BloodTorch beat eager PyTorch at 32 tokens and tied on the two-layer 128-token case. Across all 152 rows, both runs recorded 12 faster, 4 equal and 136 slower. Caller-allocated outputs use different allocation boundaries. Fixed updates do not establish time to a quality target.

[Two full runs, raw data and caveats](../benchmarks/pytorch-comparison-91-101/README.md) · [CPU profile and replay](../benchmarks/pytorch-comparison-91-101/cpu/README.md)

The measured code passed 234 Blood tests and 73 CPU compatibility rows. Local tests on one RTX 3090 passed all 228 CUDA tensor cases with zero live bytes at close. [CI and external consumers](https://github.com/tribaxat/blood-torch/actions/runs/52614321207) verified the evidence commit.

Source only. Windows x64 and Blood 0.0.25. CUDA 13 with cuBLAS is optional. No binary, model, data, Python, LibTorch or oneMKL runtime is bundled.
