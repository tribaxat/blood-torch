# BloodTorch 0.5.0 release notes

**Status** — released on 2026-12-29 as tag `v0.5.0`, source only: there is no GitHub release and no registry upload. The resolved commit, the tag's CI run and the clean installation check are linked from the [v0.5 tracker](https://github.com/tribaxat/blood-torch/issues/19).

**Supported scope** — as in v0.4.0: one Windows x64 CPU or one CUDA device, source-only distribution under the [MIT license](../LICENSE), Blood 0.0.25. Version 0.5.0 adds a tensor and autograd API next to the GPT library. It does not replace the GPT library, the workers or the command line.

## What is new

Everything below is opt-in. The [changelog](../CHANGELOG.md#050--2026-12-29) lists the issues.

| Area | Guide | What it gives you |
| --- | --- | --- |
| CPU tensors and views | [Tensors](tensor.md) | Checked shapes, single ownership, reshape, permute, slice and broadcast views. FP32 only. |
| Operators | [Operators](operators.md) | Broadcasting arithmetic, reductions and batched matrix products. |
| Reverse-mode tape | [Autograd](autograd.md) | Recorded operations, explicit gradient accumulation and `GradCheck`. |
| Parameters and optimizers | [Parameters](parameters.md), [Optimizers](optimizers.md) | Named parameters, SGD and AdamW with schedules, and two versioned byte formats. |
| Layers and losses | [Layers](layers.md) | Linear, embedding and layer normalization layers, ReLU, GELU and cross-entropy. |
| Classifier example | [Classifier](classifier.md) | A non-GPT model trained, saved and reloaded from its own package. |
| Composable GPT | [Composable GPT](composable-gpt.md) | The byte GPT built from the tape, compared with the specialized trainer. |
| CUDA tensors | [CUDA tensors](cuda-tensors.md) | Device tensors, a few operators and a device tape. Unsupported requests are typed errors. |
| Extension | [Extending](extending.md) | A custom operator and layer from another package, with device declarations. |

## What changed

- The `bloodtorch` package exports more modules. A program that imports it sees new names for tensors, operators, the tape, parameters, optimizers and layers. All root `.blood` files share one namespace, so a name in your own package that equals one of the new public names needs a rename.
- The root build also builds and runs the [tensor example](../examples/tensor/main.blood). The workspace has one more member, `examples/tensor`.
- The CUDA builds (`gpu/build.ps1`, `runtime/build.ps1 -Gpu`, `gpu/library.ps1`) copy the new root modules. The CUDA service gains `cuMemAlloc_v2` and `cuMemFree_v2`. The existing `cu*` symbol grant already covers them.
- Two new byte formats exist, `BTPS` for named parameters ([layout](parameters.md#saving-and-loading)) and `BTOP` for optimizer state ([layout](optimizers.md)). They are separate from the model files below.
- The package version is 0.5.0 in `package.blood` and `gpu/package.blood`.

## What did not change

A comparison of the v0.4.0 tag with this tree shows no change to the GPT, tokenizer, training, optimizer, checkpoint or model file code, the worker, the command line or their tests. The only edited build, CI and workspace files are those listed above, the CI workflow (`.github/workflows/cpu.yml`, four more checks: tensor, optimizers, classifier, custom layer) and `verify/consumer.ps1` (it also builds and runs the tensor example).

- The command line, the worker protocol and the preset and configurable shapes.
- BT01, BT02, BT03, BTR1, BTR2 and BTR3 layouts, magic bytes and size checks.
- The `Scheduler` grant that `blood pkg add` needs.
- The FP32 default and the experimental BF16 and FP16 CUDA paths.
- The pinned Blood 0.0.25 and LLVM-MinGW toolchain.

## Upgrade from v0.4.0

Nothing needs converting. Keep the same worker count, rows, context, dataset identity and precision settings when you continue a run, as [before](release-0.4.0.md#migration-from-v031). Install the new tag from a fresh directory with the commands below.

```powershell
'Package { name: "demo", entry: "demo.main" }' | Set-Content package.blood -Encoding ascii
blood pkg add github:tribaxat/blood-torch@v0.5.0 --name bloodtorch --caps Scheduler
blood check
blood build demo.main --release -o demo.exe
./demo.exe
```

Copy the [one-step example](../examples/one-step/main.blood) into the directory as `main.blood` first. The v0.4.0 one-step program is byte-identical in this tree. It built and ran in the root workspace with the same losses (5.5805836 to 5.4109955) as the v0.4.0 build. Commit the resolved lockfile, then compare the `bloodtorch` commit with `git ls-remote https://github.com/tribaxat/blood-torch.git 'refs/tags/v0.5.0^{}'`.

To go back, pin `@v0.4.0` again. Files written by v0.5.0 programs through the GPT library are the same as v0.4.0 files. A `BTPS` or `BTOP` file needs a v0.5.0 reader.

## Tested combinations

| Path | Evidence | Boundary |
| --- | --- | --- |
| v0.4.0 files in the current CLI and worker | [Recheck below](#recheck-v040-files) | CPU only. Seven worker cases and two CLI cases. |
| v0.4.0 scripts | [Recheck below](#run-the-v040-scripts) | The twelve CPU scripts run unchanged. |
| CPU tensors, tape and gradients | [Tensor tests](tensor.md), `./verify/tensor.ps1` | FP32. |
| Operators against plain loops | [Operator measurements](../benchmarks/operators/README.md) | Speed of the generic operators only. |
| Classifier and custom layer from other packages | `./verify/classifier.ps1`, `./verify/custom-layer.ps1` | In CI. They use the public API only. |
| Composable GPT against the specialized trainer | [Comparison](../benchmarks/composable-gpt/README.md) | Byte GPT. One update takes 1.40 to 1.60 times as long. |
| CUDA tensors and tape | [Measurements](../benchmarks/cuda-tensors/README.md), `./verify/cuda-tensors.ps1` | One RTX 3090. Not run in CI. |

## Recheck v0.4.0 files

Question: do files written by the v0.4.0 tag load, score, sample and resume in the current CLI and CPU worker as documented in [snapshots](snapshots.md)? Documented CPU behavior is exact: equal loss and equal bytes of the next continuation file.

Method. [`verify/v040-checkpoints.ps1`](../verify/v040-checkpoints.ps1) checks out the tag into a scratch worktree below `runs/`, with the shared toolchain linked in. It builds the tag's CLI and CPU worker with the tag's own `build.ps1` and `runtime/build.ps1`, and writes one file per format with the tag's builds: BT01, BT02, BTR1, BTR2, BT03, BTR3 and BTR3 with an explicit row count, plus a CLI `train small` and `train-v3 1x32` file. Each file is then handled by both builds. The script fails on any difference and removes the worktree. Input is the generated text `A little tree. ` repeated 64 times, seed 42, one update at rate 0.002.

Per case, the script compares:

1. the bytes of a file written by the current build from the same session with the tag's file (SHA-256);
2. the replies of load, `score` and `generate` from the tag's file in both workers;
3. for resumable files, the loss and the file bytes after resuming one more update (step 2) in both workers, with the same context and worker count where the file does not carry them;
4. for CLI files, the output of `score` and `eval` in both CLIs and the worker score.

```powershell
pwsh -NoProfile -File build.ps1
pwsh -NoProfile -File runtime/build.ps1
pwsh -NoProfile -File verify/v040-checkpoints.ps1
```

Result: 30 checks, 30 equal, 0 mismatches. Tag v0.4.0 resolves to commit `78e945f70a8cfef61e4a02e851f8f205cb92520f`, the same commit that `git ls-remote` reports for `refs/tags/v0.4.0^{}`. The [raw results](../benchmarks/v040-checkpoints/README.md) record the revision that was tested.

| Format | Written by | Bytes equal | Load, score, sample | Resume to step 2 |
| --- | --- | --- | --- | --- |
| BT01 | v0.4.0 worker | yes | equal, 7.62862846792448 bits/byte | not resumable |
| BT02 | v0.4.0 worker | yes | equal, 4.18526918154656 bits/byte | not resumable |
| BTR1 | v0.4.0 worker | yes | equal, 4.18526918154656 bits/byte | loss 4.732746, file equal |
| BTR2 | v0.4.0 worker | yes | equal, 4.18526918154656 bits/byte | loss 4.732746, file equal |
| BT03 | v0.4.0 worker | yes | equal, 4.34768675930765 bits/byte | not resumable |
| BTR3 | v0.4.0 worker | yes | equal, 4.34768675930765 bits/byte | loss 5.13002, file equal |
| BTR3 with 4 rows | v0.4.0 worker | yes | equal, 4.34783960888861 bits/byte | loss 5.130516, file equal |
| BT01 | v0.4.0 `train small 5` | yes | CLI `validation=4.1427197`, `eval` and worker equal | not resumable |
| BT03 | v0.4.0 `train-v3 1x32 5` | yes | CLI `validation=4.7664294`, `eval` and worker equal | not resumable |

The first resumable step after load is step 1 and the update after it is step 2. The legacy files also match the four fixed v0.3.1 hashes that `./verify/snapshots.ps1` checks. All values above came from this one run. They are not timings.

### Run the v0.4.0 scripts

The twelve v0.4.0 CPU scripts are byte-identical in this tree (`git diff v0.4.0 HEAD` shows no change). Each exited with code 0 on the tested revision.

```powershell
foreach ($s in 'resume','config','snapshots','vocabulary','memory','batches','precision','attention','accumulation','stream','ladder','test-baseline') {
    pwsh -NoProfile -File "verify/$s.ps1"
}
```

The v0.4.0 README commands also run unchanged: `config 1x32`, `plan 1x32 16 128 257 4`, `train small 5` with `score` (validation 4.1427197, near the documented 4.14), `train-v3 1x32 5` with `score` (4.7664294) and the refusal of `train 1x32` with `BT01 requires a preset shape. Use train-v3 for custom shapes.` The quick start's `git clone --branch v0.4.0` command still gives the v0.4.0 source.

## Remaining limits

- The recheck is CPU only. CUDA files written by v0.4.0 were not loaded here. The documented CUDA tolerance of 0.0001 absolute loss is unchanged and was not rechecked. Run `./verify/snapshots.ps1 -Gpu` on a CUDA host.
- One machine, one Windows x64 platform, one run. CPU results are exact for the same worker count. A different CPU count or build flags are not covered.
- The tag's install is checked by its own CI run, in the step "Install the published tag outside the workspace". Repeat it with `./verify/consumer.ps1 -Revision <sha>`.
- The CUDA tape supports a few operators. Operators, dtypes and performance are described in the individual guides, not repeated here.
- The recheck covers files, not training quality. It adds no speed claim.

## Reproducing the checks

```powershell
./build.ps1
./verify/tensor.ps1
./runtime/build.ps1
./verify/resume.ps1
./verify/snapshots.ps1
./verify/config.ps1
./verify/test-baseline.ps1
./verify/v040-checkpoints.ps1
./verify/candidate.ps1
./verify/consumer.ps1 -Revision (git rev-parse HEAD)
```

The last command needs a pushed revision. See the [CPU workflow](https://github.com/tribaxat/blood-torch/actions/workflows/cpu.yml) for the CI run and the [changelog](../CHANGELOG.md) for the full list of changes.
