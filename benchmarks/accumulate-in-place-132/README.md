# In-place accumulation: default graph identity and CUDA parity

Record for the open criteria of issue [#132](https://github.com/tribaxat/blood-torch/issues/132). Nothing here is a timing. Raw files are unedited output of [`verify/default_identity.ps1`](../../verify/default_identity.ps1) and [`verify/accumulate_in_place.ps1`](../../verify/accumulate_in_place.ps1). `default-path/snapshots.csv` is derived: the size and SHA-256 of the snapshot files, which are not kept (14 MB).

## Result

1. **The generated modules of the default path are byte-identical.** For the sizes small, medium and large, the PTX and the list of cuBLAS commands (every clear, product and launch with all operands) of six default graphs each are the same in three revisions: `b79715f` (the parent of #132 on main), `5313f6f` (current main) and this branch. The graphs are the FP32, BF16 and FP16 training graphs at 4 x 128, the FP32 training graph with tiled attention (1 x 1024), with learned memory (vocabulary 768, 4 x 256) and the frozen graph of the teacher. That is 36 files, listed with SHA-256 in [`default-path/modules.csv`](default-path/modules.csv), all `identical=True`. The scoring and decoding graphs are not dumped, but they use the same unchanged forward kernels. The modules of other sizes, contexts and the recompute graph of #131 are not compared.
2. **One ordinary CUDA step cannot prove bit identity, and does not contradict it.** Two runs of the same build already differ, because the gradient and the norm use floating-point atomic additions in no fixed order (see the [CUDA guide](../../gpu/AGENTS.md)). Three steps per build and dtype gave 3 distinct snapshots each ([`steps.csv`](default-path/steps.csv), `snapshots.csv`). Before against after differs by at most 7.3e-8 in the weights (FP16), while repeats of one build spread up to 1.1e-7. An earlier run of the same script ([`earlier-run-1`](default-path/earlier-run-1/steps.csv)) shows the same. So the claim of bit identity rests on the identical modules, the same driver and the same cuBLAS, not on the step.
3. **The plan equals the allocation and adds exactly the packet.** [`parity/plan.csv`](parity/plan.csv): one gradient vector, 2,048 extra bytes for 512 targets. `accumulate-plan` at sizes small and medium checks it for three dtypes ([`parity/accumulate-plan-*.txt`](parity)).
4. **Each overwriting write is refused by name.** In the same files, for each dtype, five mutations of the graph (the weight-gradient product, the bias, layer norm and embedding kernels, and a clear that runs on every packet) each give `accumulation refused: N <kind> overwrite the gradient instead of adding to it`, and the unmutated graph gives an empty refusal. The same mutations are inert without accumulation and leave the PTX unchanged. The counter itself is tested in CI by three tests in [`budget_tests.blood`](../../budget_tests.blood), each kind with a valid and an overwriting sequence.
5. **CUDA parity on one RTX 3090** ([`parity/parity.csv`](parity/parity.csv), console in `parity/console.txt`). Eight micro-batches against one large batch, largest differences in weights: FP32 1.9e-6, BF16 1.2e-5, FP16 6.2e-5. Against the worker built from `b79715f` (two gradient vectors): 6.0e-8, 9.0e-8 and 1.3e-6. Against the CPU worker in FP32: 1.3e-6. Limits of the script are 5e-4 for weights and EMA. An FP16 ordinary step is not compared, because it differs from an accumulated one by 7.6e-4 in weights with either graph.

## Setup

| Item | Value |
| --- | --- |
| GPU, driver | NVIDIA GeForce RTX 3090, 24,576 MiB, driver 621.14, CUDA 13 toolchain in `.tools/cu13` |
| Older revision | `b79715f`, with the `dump-plans` function of `gpu/main.blood` copied in (it reads only `Plan`, `graph` and `Matmul`, which exist unchanged there). That is the only change to it. The script reports the tracked files as modified for this reason |
| Current main | `5313f6f`, the same copy of `dump-plans` |
| This branch | `5313f6f` plus the commit that holds this record. The parity run used that tree before the documents and this record were added |
| Workers | `runtime/build.ps1 -Gpu` in each checkout. The GPU was used alone (lock `gpu`) |

## Repeat

```powershell
# in a checkout of the older revision: copy dump_plans and its two lines in gpu() from gpu/main.blood, then
pwsh -NoProfile -File gpu/build.ps1; pwsh -NoProfile -File runtime/build.ps1 -Gpu
# in this checkout
pwsh -NoProfile -File gpu/build.ps1; pwsh -NoProfile -File runtime/build.ps1 -Gpu; pwsh -NoProfile -File runtime/build.ps1
pwsh -NoProfile -File verify/default_identity.ps1 -Before <older checkout>
pwsh -NoProfile -File verify/accumulate_in_place.ps1 -Gpu -Before <older checkout>/runs/bloodtorch-cuda.exe
```

## Limits

- One GPU, one driver, one seed and one 1x32 model for the step. The bit comparison covers the generated modules, not the run of the driver.
- The graph-level mutation check and the parity runs are outside CI (no GPU and no CUDA toolchain there). The CI test covers the counter only.
- The counter goes by the base offset of a store or product. A write that starts below the gradient range and reaches into it is not seen.
- The memory saved at 1.28B parameters is still not measured.
