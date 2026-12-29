# Project profile

Facts that depend on the toolchain or layout. Agent guides point here instead of repeating them. Checked against revision `7da686b` on 28 December 2026.

## Components

| Path | Purpose | Notes |
| --- | --- | --- |
| Root `*.blood` | CPU library, model, optimizer, tokenizer and checkpoints. Tests are in `checks.blood` and the `*_tests.blood` files. | Package `bloodtorch` |
| [cli](../cli/main.blood) | Command-line trainer | Package `btcli`, imports the root package |
| [gpu](../gpu/main.blood) | CUDA graph, PTX generation, cuBLAS bindings and standalone trainer | Built from staged copies in `runs/gpu-build` |
| [runtime](../runtime/README.md) | JSON-lines training workers for CPU and CUDA | Built from staged copies in `runs/worker-cpu` and `runs/worker-cuda` |
| [examples/one-step](../examples/one-step/main.blood) | Smallest library consumer | Built and run by `build.ps1` |
| [examples/tensor](../examples/tensor/main.blood) | Tensor storage consumer | Built and run by `build.ps1` |
| `verify/` | Checks, benchmarks and optional PyTorch comparisons | PowerShell 7, with Python and C++ references |
| [benchmarks](../benchmarks/v0.3.1/README.md) | Recorded measurements | Evidence, not generated output |

The [workspace](../workspace.blood) members are the root, `cli`, `examples/one-step` and `examples/tensor`. A root build does not compile `gpu/` or `runtime/`.

[Staged module lists](../scripts/modules.ps1) specify the model shared with the parity fixture, the training modules used by both workers and the trainer, and the tensor modules for CUDA. The [worker build](../runtime/build.ps1) adds the worker-only modules. Test from empty staging directories after renaming a module so stale copies cannot mask an omission.

## Toolchain

- Windows x64, PowerShell 7.4 or later for most of `verify/`, Visual Studio 2022 C++ tools and a Windows SDK.
- Blood 0.0.25 and LLVM-MinGW 20261215, pinned by SHA-256 in [bootstrap.ps1](../bootstrap.ps1) and installed into the ignored `.tools/`.
- CUDA 13 with cuBLAS for GPU work, found through `BLOODTORCH_CUDA` or `.tools/cu13`. See the [GPU setup](../GPU.md#gpu-setup).
- The package version is 0.5.0 in `package.blood` and `gpu/package.blood`, checked by `verify/candidate.ps1`. The v0.5.0 tag marks this release. See the [release notes](release-0.5.0.md).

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
. ./scripts/windows.ps1
$env:Path = "$PWD\.tools\llvm\bin;$env:Path"
$env:BLOOD_CC = "$PWD\.tools\llvm\bin\clang-23.exe"
$env:LIB = "$msvc\lib\x64;$sdk\ucrt\x64;$sdk\um\x64;$env:LIB"
.tools\bin\blood.exe test -k <text>
```

Use `.tools\bin\blood.exe test --list` for the names. A filter that matches nothing exits with code 2. The `--engine vm` option needs no compiler but stops without a verdict on the heavier tests.

Test results are cached. Set `$env:BLOOD_NO_VERDICT_CACHE = '1'` for a fresh run.

No single local command matches CI. `build.ps1` covers its library step. The full list of CPU checks is in the [workflow](../.github/workflows/cpu.yml). CUDA is never tested in CI.

## Contracts

| Contract | Source |
| --- | --- |
| Model files BT01, BT02 and BT03, resumable files BTR1, BTR2 and BTR3 | [Snapshots](snapshots.md) and the [library guide](library.md#bt01-file-format) |
| Worker requests and replies | [Worker guide](../runtime/README.md#session-protocol) and [worker.blood](../runtime/worker.blood) |
| Correctness thresholds against the CPU reference | [Baseline](baseline.md#what-must-match) |
| Library API | [Library guide](library.md) |

## Boundaries

- Training and inference use no Python or LibTorch. Comparison programs stay in `verify/`.
- The CPU path is the correctness reference for CUDA.
- Work for the five companion projects belongs in their repositories. See the [ecosystem](ecosystem.md).

## Delivery

GitHub, with one workflow on Windows for every push and pull request. Tags starting with `v` also test an external package install.

## Unknown

- Whether agents other than Claude Code load the guides. Nobody has tested one.
- Whether any platform other than Windows x64 works. None has been tested.
