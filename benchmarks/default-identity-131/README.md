# Default graph identity of recompute

Record for the open criterion of issue [#131](https://github.com/tribaxat/blood-torch/issues/131): without `"recompute":true` the CUDA graph is the one of the previous release. Nothing here is a timing. The raw files are unedited output of [`verify/default_identity.ps1`](../../verify/default_identity.ps1), run once.

## Result

1. **The generated modules of the default path are byte-identical to v0.6.2.** For small, medium and large, the PTX and the cuBLAS command list of the six default graphs (fp32, bf16, fp16, tiled attention, learned memory, frozen) are the same 36 files in both revisions: 36 of 36 SHA-256 values equal ([`modules.csv`](modules.csv)). The graphs differ only through `recompute`, which defaults to false, so the release and this branch build the same kernels and commands for every request without the flag. This also covers every merged change between v0.6.2 and this commit, so no second baseline was needed to isolate #131.
2. **One ordinary step is not bit-identical, and this record does not claim it.** The gradient and the norm use floating-point atomic additions in no fixed order (see the [CUDA guide](../../gpu/AGENTS.md)), so two runs of the same build already differ. Three steps per build and dtype gave three distinct snapshots in both builds ([`steps.csv`](steps.csv)). The largest difference in the weights between v0.6.2 and this branch (first run of each) was 6.0e-8 (fp32), 2.4e-8 (bf16) and 1.1e-7 (fp16), below the spread between repeats of one build (up to 1.2e-7 after, 1.1e-7 before). So the claim of unchanged default behavior rests on the identical modules, the same driver and the same cuBLAS, not on the step.

## Setup

| Item | Value |
| --- | --- |
| GPU, driver | NVIDIA GeForce RTX 3090, driver 621.14, CUDA 13 toolchain of `.tools/cu13`, GPU used alone under the `gpu` lock |
| Before | tag v0.6.2, commit `694d7033dfac85b91abb4c4384dd9415a11e2520`, plus the `dump-plans` function of `gpu/main.blood` as [`dump-plans-b79715f.diff.txt`](dump-plans-b79715f.diff.txt) (applies with `git apply --3way`). The function reads only `Plan`, `graph` and `Matmul`. `revisions.txt` reports the tree as modified for this reason |
| After | `58bfb133fcd715a2711fd01506bc36a9a0fedb3a` (main at the start of this branch). The files `gpu/`, `graph*` and `runtime/worker.blood` were not touched by the branch, the only modified tracked files at the run were the documents and `verify/recompute.ps1` of the same change, hence `modified_tracked_files=True` |
| Step | model `1x32`, seed 42, 8 rows, one step of 1,032 ids, `rate=0.002`, three runs per side and dtype |
| Not kept | the `.btr` snapshots and the 72 dumped module files (14 MB), which the hashes in `modules.csv` identify. `replies/` holds the step replies |

## Repeat

```powershell
# in a checkout of v0.6.2
git apply --3way <this checkout>/benchmarks/default-identity-131/dump-plans-b79715f.diff.txt
pwsh -NoProfile -File gpu/build.ps1; pwsh -NoProfile -File runtime/build.ps1 -Gpu
# in the checkout to compare, with the GPU lock held
pwsh -NoProfile -File gpu/build.ps1; pwsh -NoProfile -File runtime/build.ps1 -Gpu
pwsh -NoProfile -File verify/default_identity.ps1 -Before <v0.6.2 checkout>
```

## Limits

- Scoring and decoding graphs are not dumped. They use the same unchanged forward kernels.
- The step check is a difference of one ordinary step, not a proof. Only the modules are compared byte for byte.
- One GPU, one run. Recompute itself (the opt-in graph) is covered by [`verify/recompute.ps1`](../../verify/recompute.ps1) and [`recompute-cost-131`](../recompute-cost-131/README.md).
