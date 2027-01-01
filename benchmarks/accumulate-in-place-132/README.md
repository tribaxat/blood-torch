# In-place accumulation: default graph identity and CUDA parity

Record for the open criteria of issue [#132](https://github.com/tribaxat/blood-torch/issues/132). Nothing here is a timing. Raw files are unedited output of [`verify/default_identity.ps1`](../../verify/default_identity.ps1) and [`verify/accumulate_in_place.ps1`](../../verify/accumulate_in_place.ps1). `default-path/snapshots.csv` is derived: the size and SHA-256 of the snapshot files, which are not kept (14 MB). Each run folder holds `revisions.txt`, the commit ids and whether tracked files were modified. The runs in `default-path/` and `parity/earlier-run/` ran before the reviewed head and their `revisions.txt` use the older wording `dirty=True`. The runs in `default-path/head-run/` and `parity/` ran on the reviewed head.

## Result

1. **The generated modules of the default path are byte-identical.** For the sizes small, medium and large, the PTX and the list of cuBLAS commands (every clear, product and launch with all operands) of six default graphs each are the same. The graphs are the FP32, BF16 and FP16 training graphs at 4 x 128, the FP32 training graph with tiled attention (1 x 1024), with learned memory (vocabulary 768, 4 x 256) and the frozen graph of the teacher. That is 36 files per run, each `identical=True`. Every comparison is `b79715f` (the parent of #132 on main) as before against one other revision as after:
   - [`default-path/head-run`](default-path/head-run/modules.csv): this branch at the reviewed head `5ab2d0e`, clean tree (`revisions.txt`).
   - [`default-path/modules.csv`](default-path/modules.csv): current main `5313f6f` (`default-path/revisions.txt`).
   - three runs before the head (one against the tree of this branch before the commit) gave the same hashes. Only [`earlier-run-1`](default-path/earlier-run-1/modules.csv) of them is kept.
   All runs give the same 36 SHA-256 values, so main and this branch also agree with each other. The scoring and decoding graphs are not dumped, but they use the same unchanged forward kernels. The modules of other sizes, contexts and the recompute graph of #131 are not compared. The module comparison covers the command list and the kernels only. The host code that launches and orders them (`gpu/main.blood`, `gpu/train.blood`, the worker) changed and is **not** verified by it.
2. **One ordinary CUDA step cannot prove bit identity, and the record does not claim it.** Two runs of the same build already differ, because the gradient and the norm use floating-point atomic additions in no fixed order (see the [CUDA guide](../../gpu/AGENTS.md)). Three steps per build and dtype gave 3 distinct snapshots each in every run ([`head-run/steps.csv`](default-path/head-run/steps.csv), [`steps.csv`](default-path/steps.csv), `snapshots.csv`). On the head run, before against after differs by at most 4.4e-8 in the weights (FP32; BF16 1.2e-8, FP16 4.0e-8), against a spread of up to 1.5e-7 between repeats of one build. An earlier run of the same script ([`earlier-run-1`](default-path/earlier-run-1/steps.csv)) shows the same. The script records these differences and never fails on them. So the step is not bit-identical, and the claim of identical default behavior rests on the identical modules, the same driver and the same cuBLAS, not on the step.
3. **The plan equals the allocation and adds exactly the packet.** [`parity/plan.csv`](parity/plan.csv): one gradient vector, 2,048 extra bytes for 512 targets. `accumulate-plan` at sizes small and medium checks it for three dtypes ([`parity/accumulate-plan-*.txt`](parity)).
4. **Each overwriting write is refused by name.** In the same files, for each dtype, five mutations of the graph (the weight-gradient product, the bias, layer norm and embedding kernels, and a clear that runs on every packet) each give `accumulation refused: N <kind> overwrite the gradient instead of adding to it`, and the unmutated graph gives an empty refusal. The same mutations are inert without accumulation and leave the PTX unchanged. CI runs only the counter: [`budget_tests.blood`](../../budget_tests.blood) feeds it hand-written products, stores and clears (kinds product, store, clear; bias, layer norm and embedding all count as the kind store) and does not build a graph. A real kernel that turned into an overwrite is therefore found only by this GPU-side check (`gpu/` is a separate package with CUDA bindings and is not part of the CI test package).
5. **CUDA parity on one RTX 3090** ([`parity/parity.csv`](parity/parity.csv), console in `parity/console.txt`, run on the reviewed head). Eight micro-batches against one large batch, largest differences in weights: FP32 1.9e-6, BF16 1.2e-5, FP16 6.2e-5. Against the worker built from `b79715f` with the `dump-plans` patch (two gradient vectors): 3.1e-8, 4.6e-6 and 7.2e-7. Against the CPU worker in FP32: 1.3e-6. Limits of the script are 5e-4 for weights and EMA. An ordinary FP16 step is not compared at all. The script skipped it since before this change, and this record has no measurement of it, so no claim is made about it. The earlier run on the tree before the documents ([`parity/earlier-run`](parity/earlier-run/parity.csv)) gave the same order of size (former path 6.0e-8, 9.0e-8, 1.3e-6; the differences between runs are attributed to the atomic ordering).
6. **Clear and the sanctioned kernels.** The counter skips the kernels that the builder marks as accounted (the gradient clear and the averaging kernel), and it does not see raw `st.global` lines written through `k.line` (the attention and distillation kernels). A clear that ran on every packet is caught by the mutation `clear`, which adds a second clear, and a clear kernel that lost its skip on the reset flag should make eight micro-batches differ from one large batch (only the last packet's gradient would remain). That was not tested by a deliberate mutation. Those kernels are trusted by construction, and only the parity rows above would show such an error.

## Setup

| Item | Value |
| --- | --- |
| GPU, driver | NVIDIA GeForce RTX 3090, 24,576 MiB, driver 621.14, CUDA 13 toolchain in `.tools/cu13` |
| Older revision | `b79715f` plus the `dump-plans` function of `gpu/main.blood` and its dispatch line, as [`default-path/dump-plans-b79715f.diff.txt`](default-path/dump-plans-b79715f.diff.txt). The function reads only `Plan`, `graph` and `Matmul`, which exist unchanged there. The script reports the tracked file as modified for this reason (`modified_tracked_files=True`). The head run used a checkout built from this diff, which was reconstructed from the branch for this record. The earlier runs used a hand copy of the same function |
| Current main | `5313f6f` with the same function ([`dump-plans-5313f6f.diff.txt`](default-path/dump-plans-5313f6f.diff.txt), applies to `gpu/main.blood` there). The earlier runs used a hand copy. The diff of `5313f6f` was not rebuilt |
| This branch | Head runs: commit `5ab2d0ef54fd1381be67087c5f53c942b6e26b4f`, tree `803d0a1e8f031a8acc922269c40b0d665ad17d64`, no modified tracked file. Later commits of the branch change only documents, benchmark files and one comment of `verify/accumulate_in_place.ps1`. The earlier runs used `5313f6f` plus this change before the documents were added |
| Workers | `runtime/build.ps1 -Gpu`, `gpu/build.ps1` and `runtime/build.ps1` in each checkout. The GPU was used alone (lock `gpu`) |

## Repeat

```powershell
# in a checkout of b79715f
git apply <this checkout>/benchmarks/accumulate-in-place-132/default-path/dump-plans-b79715f.diff.txt
pwsh -NoProfile -File gpu/build.ps1; pwsh -NoProfile -File runtime/build.ps1 -Gpu
# in this checkout
pwsh -NoProfile -File gpu/build.ps1; pwsh -NoProfile -File runtime/build.ps1 -Gpu; pwsh -NoProfile -File runtime/build.ps1
pwsh -NoProfile -File verify/default_identity.ps1 -Before <older checkout>
pwsh -NoProfile -File verify/accumulate_in_place.ps1 -Gpu -Before <older checkout>/runs/bloodtorch-cuda.exe
```

## Limits

- One GPU, one driver, one seed and one 1x32 model for the step. The bit comparison covers the generated modules, not the run of the driver.
- The graph-level mutation check and the parity runs are outside CI (no GPU and no CUDA toolchain there). The CI test covers the counter only, with hand-written calls.
- Kernels the builder marks as accounted, and raw `st.global` lines written through `k.line`, are not counted. They are trusted by construction (result 6).
- Host-side launch and ordering code outside the command list is not verified by the module comparison.
- The counter goes by the base offset of a store or product. A write that starts below the gradient range and reaches into it is not seen.
- The memory saved at 1.28B parameters is still not measured.
