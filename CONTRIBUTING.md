# Contributing to BloodTorch

Coding agents and people using them should also read [AGENTS.md](AGENTS.md).

For CPU work, run `pwsh -File bootstrap.ps1` once and `pwsh -File build.ps1` after an edit. The build runs the tests and imports the package from a separate Blood program. Set `$env:BLOOD_NO_VERDICT_CACHE = '1'` for a fresh test run.

For GPU changes, run `pwsh -File gpu/build.ps1` and then `pwsh -File gpu/run.ps1 check small`, repeating the last command with `medium` and `large`. The check compares a complete training update with the CPU implementation. Describe which sizes and hardware you tested.

Keep the training path independent of Python and LibTorch. Comparison programs belong in `verify/`. Include a small test for mathematical changes and keep existing BT01 checkpoints readable. If you change the layout, introduce a new file version and document how readers identify it.

Use the [v0.3.1 baseline](docs/baseline.md) to check a scaling change on matched synthetic inputs. For a performance claim, include the GPU and driver, software versions, input hashes, timing boundaries, every measured window and held-out loss. [The benchmark protocol](GPU.md) describes the reference workload. Avoid committing toolchains, generated executables, model files or personal data.

Please report the command, expected behavior and actual output in issues. Contributions are welcome under the [MIT license](LICENSE).
