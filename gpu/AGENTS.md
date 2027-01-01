# CUDA guide

Applies to `gpu/`. Follow the [root guide](../AGENTS.md) and [verification guide](../verify/AGENTS.md).

## Build and check

Needs the CUDA 13 toolkit in `BLOODTORCH_CUDA` or `.tools/cu13`. See the [GPU setup](../GPU.md#gpu-setup).

```powershell
pwsh -NoProfile -File gpu/build.ps1
pwsh -NoProfile -File gpu/run.ps1 check small
pwsh -NoProfile -File gpu/run.ps1 check medium
pwsh -NoProfile -File gpu/run.ps1 check large
pwsh -NoProfile -File gpu/run.ps1 check small 768 256
pwsh -NoProfile -File gpu/run.ps1 check small 1024 512
pwsh -NoProfile -File gpu/run.ps1 accumulate-plan small
pwsh -NoProfile -File gpu/run.ps1 dump-plans small runs/plans
```

`accumulate-plan` and `dump-plans` cover learned memory. Run other subcommands with `pwsh -NoProfile -File gpu/run.ps1 <subcommand>`.

| Subcommand | What it does |
| --- | --- |
| `workspace 20 1280000000` | Loads one 20 GiB module, replays it once and compares the gradient norm with FP64. Run it through [verify/large_workspace.ps1](../verify/large_workspace.ps1). See [large workspace](../docs/large-workspace.md). |
| `accumulate-plan` | Builds the accumulating graphs without a device. Checks their plan, their added bytes and the refusal of each overwriting write: a product, the bias, layer norm and embedding kernels and a clear. See [accumulation](../docs/accumulation.md). |
| `dump-plans SIZE DIR` | Writes the PTX and command list of the default graphs for `verify/default_identity.ps1`. |
| `check-batch 8x320 4 128` | Checks a custom shape, row count and context. |
| `ceiling-plan SIZE VOCAB ROWS CONTEXT [GIB]` | Builds the accumulating graphs with and without recompute at the full shape without a device. Prints plan, allocation and the shortfall on a GIB device. |
| `ceiling-open SIZE VOCAB ROWS CONTEXT` | Opens a downscaled graph on the GPU and compares allocation with plan. See the [model ceiling](../docs/memory.md#model-ceiling) and `verify/model_ceiling.ps1 -Gpu`. |
| `check-recompute 4x128 16 128` | Compares the recompute graph with the default one and the CPU. See [recompute](../docs/memory.md#recompute). |

After a change to a graph builder without recompute, confirm `check small` still reports the same `workspace_bytes` and `generated_kernels`. `gpu/build.ps1 -CheckOnly` type-checks without linking.

## Rules

- The CPU implementation is the reference. `check` compares a complete first update with it. The limits are in [what must match](../docs/baseline.md#what-must-match). Fix a mismatch instead of raising a limit.
- `gpu/build.ps1` compiles copies in `runs/gpu-build`. Edit the sources here, never the copies.
- The CUDA worker and `gpu/library.ps1` also compile these files. After a change to a shared file, run `runtime/build.ps1 -Gpu` and `gpu/library.ps1 -Run`.
- FP32 is the default. BF16 and FP16 are opt-in and keep FP32 storage. See [precision](../docs/precision.md).
- CUDA runs are not bit-exact because of floating-point atomic reductions. Compare with tolerances, not hashes.
- The PTX target is sm_86, tested on one RTX 3090. Do not claim support for other hardware without a run.
- If you change an allocation, check that the [memory plan](../docs/memory.md) still matches it.
- For [CUDA tensors](../docs/cuda-tensors.md), run `pwsh -NoProfile -File verify/cuda-tensors.ps1` alone. Check the case count, failures and live bytes at close. The trainer checks exercise a different path.
- Keep device limits, error timing, CPU parity and cache ownership documented with the change. Preserve exact comparisons wherever the test requires them.
- `backend_cuda.blood` is the CUDA adapter of the [backend contract](../docs/backend.md). Keep its method names, errors and counters equal to `CpuBackend`. A refusal must leave live bytes and counters unchanged. Check with `verify/backend.ps1 -Gpu` alone on the GPU.
- Run GPU checks with no other GPU job running.
