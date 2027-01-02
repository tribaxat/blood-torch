# Project profile

Toolchain and layout checked against `1fa3927` on 29 December 2026. See the [root guide](../AGENTS.md) for shared file and test conventions and the [setup record](ai-setup.md) for review workflows.

## Components

| Path | Purpose | Notes |
| --- | --- | --- |
| Root `*.blood` | CPU library, tensors, tape, model, optimizers, tokenizer and checkpoints. Tests are in `checks.blood`, `stories.blood` and `*_tests.blood`. | Package `bloodtorch` |
| [cli](../cli/main.blood) | Command-line trainer | Package `btcli`, imports the root package |
| [gpu](../gpu/main.blood) | CUDA graph, PTX generation, cuBLAS bindings and standalone trainer | Built from staged copies in `runs/gpu-build` |
| [Conformance suite](conformance.md) | `conformance.blood` (CPU reference, pinned fixture, `measure`) and `verify/conformance-cuda.blood.txt`: what a CPU or CUDA candidate must reproduce and with which tolerances |
| [Backend contract](backend.md) | `backend_contract.blood` (CPU adapter, shared types) and `gpu/backend_cuda.blood` (CUDA adapter): device request, capabilities, dispatch counts, memory accounting | Root module in the library. The CUDA adapter is in the CUDA build only |
| [vulkan](vulkan.md) | Vulkan binding, SPIR-V generator, matrix product, GELU, layer norm and one training update with their check. Not used by the trainer or workers yet. | Built from staged copies in `runs/vulkan-build`, with the root model as reference |
| [runtime](../runtime/README.md) | JSON-lines training workers for CPU and CUDA | Built from staged copies in `runs/worker-cpu` and `runs/worker-cuda` |
| [examples/one-step](../examples/one-step/main.blood) | Smallest library consumer | Built and run by `build.ps1` |
| [examples/tensor](../examples/tensor/main.blood) | Tensor storage consumer | Built and run by `build.ps1` |
| [Independent examples](../examples/AGENTS.md) | Classifier, composable GPT and custom layer | Checked from separate packages by scripts in `verify/` |
| `verify/` | Checks, benchmarks and optional PyTorch comparisons | PowerShell 7, with Python and C++ references |
| [benchmarks](../benchmarks/v0.3.1/README.md) | Recorded measurements | Evidence, not generated output |

The [workspace](../workspace.blood) members are the root, `cli`, `examples/one-step` and `examples/tensor`. A root build does not compile `gpu/`, `vulkan/` or `runtime/`.

On its first run, [build.ps1](../build.ps1) creates an ignored
`runs/package.blood` if absent. Blood stops root source discovery at this
package boundary, so scratch programs under `runs/` stay outside the build.
Use `build.ps1 -CheckOnly` before direct compiler commands in a fresh
checkout containing scratch sources. The build preserves existing manifests.
Keep tracked text in UTF-8. The [candidate check](../verify/candidate.ps1)
validates the committed bytes and names a file with invalid encoding.

### Staged module lists

A root module joins a list only when a file that is already staged uses it. Otherwise it needs no entry. Test the builds below from empty staging directories after adding or renaming a module, so stale copies cannot mask an omission.

| List | Staged by |
| --- | --- |
| `$modelModules` in [scripts/modules.ps1](../scripts/modules.ps1) | The Vulkan check and the optional parity fixture, and both workers and the CUDA trainer through the training list |
| `$trainingModules` in the same file, which adds to the model list | Both workers and the CUDA trainer |
| `$cudaTensorModules` in the same file | The CUDA worker and the CUDA trainer |
| `$deviceModules` in the same file | The CPU worker only |
| `$workerModules` in [runtime/build.ps1](../runtime/build.ps1): the training list, the worker-only modules, then the CUDA tensor list or the device list | Both workers |

The [Vulkan build](../vulkan/build.ps1) takes the model list and names `adamw` and `stories` itself. It does not use the training list.

## Toolchain

- Windows x64, PowerShell 7.4 or later for most of `verify/`, Visual Studio 2022 C++ tools and a Windows SDK.
- Blood 0.0.25 and LLVM-MinGW 20261215, pinned by SHA-256 in [bootstrap.ps1](../bootstrap.ps1) and installed into the ignored `.tools/`. The [Vulkan check on macOS](vulkan.md#macos) has its own setup.
- CUDA 13 with cuBLAS for GPU work, found through `BLOODTORCH_CUDA` or `.tools/cu13`. See the [GPU setup](../GPU.md#gpu-setup).
- The package version is 0.6.2 in `package.blood` and `gpu/package.blood`, checked by `verify/candidate.ps1`, in `vulkan/package.blood` and as `WORKER_VERSION` in `runtime/worker.blood` (checked by `verify/worker_handshake.ps1`). See the [v0.6.2 release notes](release-0.6.2.md).

## Commands

Run from the repository root in PowerShell.

| Purpose | Command |
| --- | --- |
| Install the pinned tools | `pwsh -NoProfile -File bootstrap.ps1` |
| Type-check the library, CLI and example | `pwsh -NoProfile -File build.ps1 -CheckOnly` |
| Check, test, build and run the example | `pwsh -NoProfile -File build.ps1` |
| Build the CPU worker | `pwsh -NoProfile -File runtime/build.ps1` |
| Build the CUDA worker | `pwsh -NoProfile -File runtime/build.ps1 -Gpu` |
| Build the CUDA trainer | `pwsh -NoProfile -File gpu/build.ps1` |

To run matching tests only, set the compiler paths once per session. `build.ps1` sets them only for its own run.

```powershell
pwsh -NoProfile -File build.ps1 -CheckOnly
if ($LASTEXITCODE) { throw 'Workspace check failed' }
. ./scripts/windows.ps1
$env:Path = "$PWD\.tools\llvm\bin;$env:Path"
$env:BLOOD_CC = "$PWD\.tools\llvm\bin\clang-23.exe"
$env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
$env:BLOOD_NO_VERDICT_CACHE = '1'
.tools\bin\blood.exe test -k translation
```

Replace `translation` with a substring of a test name from `.tools\bin\blood.exe test --list`. A filter that matches nothing exits with code 2. The `--engine vm` option needs no compiler but stops without a verdict on the heavier tests.

Test results are cached. Set `$env:BLOOD_NO_VERDICT_CACHE = '1'` for a fresh run.

No single local command matches CI. `build.ps1` covers its library step. Select additional checks from the [coverage map](test-coverage.md) and [verification guide](../verify/AGENTS.md). The full list of CPU checks is in the [workflow](../.github/workflows/cpu.yml). CUDA is never tested in CI.

## Contracts

| Contract | Source |
| --- | --- |
| Model files BT01, BT02 and BT03, resumable files BTR1, BTR2 and BTR3 | [Snapshots](snapshots.md) and the [library guide](library.md#bt01-file-format) |
| Frozen GPT-2 bases BTP1 and BTP2 | [Worker guide](../runtime/README.md#files-and-recovery) and the [BTP2 guide](btp2.md) |
| Dense Qwen3-4B tensor names, shapes and conventions | [Qwen3-4B descriptor](qwen3.md) |
| Worker requests and replies | [Session protocol](../runtime/README.md#session-protocol), [predictor descriptor](../runtime/README.md#predictor-descriptor) and [worker.blood](../runtime/worker.blood) |
| Correctness thresholds against the CPU reference | [Baseline](baseline.md#what-must-match) |
| Library API | [Library guide](library.md) |
| Paired image and text inputs, preprocessing version 1 | [Paired inputs](paired-inputs.md) |
| Reference tokens, logits and continuations, version 1 | [Reference fixtures](reference-fixtures.md) |
| Portable scratch-training preset, version 1 | [Portable preset](portable-preset.md) |
| Patch embedding, patch order and position tables | [Patch embedding](patch-embedding.md) |

## Boundaries

- Training and inference use no Python or LibTorch. Comparison programs stay in `verify/`.
- The CPU path is the correctness reference for CUDA.
- Work for the five companion projects belongs in their repositories. See the [ecosystem](ecosystem.md).

## Delivery

GitHub, with one workflow on Windows for every push and pull request. Tags starting with `v` also test an external package install.

## Unknown

- Guide and skill discovery in clients outside the [tested Codex and Claude Code setups](ai-setup.md#how-to-verify).
- Whether any platform other than Windows x64 works. Only the [Vulkan check program](vulkan.md#macos) has been built and run elsewhere, on macOS arm64.
