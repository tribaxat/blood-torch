# Worker guide for agents

Applies to `runtime/`. Follow the [root guide](../AGENTS.md). Keep the [worker guide](README.md) and [coverage map](../docs/test-coverage.md) synchronized with request behavior.

## Build and check

```powershell
pwsh -NoProfile -File runtime/build.ps1
pwsh -NoProfile -File verify/resume.ps1
pwsh -NoProfile -File verify/worker_errors.ps1
```

For CUDA changes add `runtime/build.ps1 -Gpu` and the matching `verify/` script with `-Gpu`.

## Rules

- `worker.blood` is shared. `cpu/backend.blood` and `cuda/backend.blood` provide the same functions. Change both when the interface changes, then build both workers.
- `runtime/build.ps1` compiles copies in `runs/worker-cpu` and `runs/worker-cuda`. A new file here must be added to its copy list. Edit the sources, never the copies.
- File access for BTP2 is in `btp2_file.blood` here, never in the root `btp2.blood`: a root definition that needs `std.sys.Fs` is refused for a consumer that installs with only the Scheduler grant. `verify/btp2.ps1` checks this.
- The space reservation of every save is in `snapshot_file.blood`, staged by `build.ps1`. `verify/snapshots.ps1` stages it with `snapshot_file_tests.blood` in a package whose tests may use files and runs them.
- Standard output carries one JSON reply per request line. Do not print anything else there.
- Existing requests keep their meaning and defaults. Add optional fields and document them in the [session protocol](README.md#session-protocol).
- A rejected `context` or live `restore` must leave the active job unchanged.
- A refusal that keeps the worker alive returns `{"error":"<name>"}` and must leave state and files unchanged. List it in the [errors table](README.md#errors) and `verify/worker_errors.ps1`.
- For recoverable errors, compare the next valid operation against an uninterrupted control. Include the sampler, step and optimizer in replay checks. Check skipped mixed-precision updates with `verify/precision.ps1 -Gpu`.
- CPU replay is exact. After a restore, the next step must reproduce the loss and the complete saved state. CUDA replay uses the tolerance in [snapshots](../docs/snapshots.md#verification).
- Saves never replace an existing file.
- The host owns documents, external sampling and schedules. Do not store them in a checkpoint.
- For a snapshot change, run `verify/snapshots.ps1`. It checks files from the v0.3.1 formats.
- For writer changes, also run `verify/snapshot-writers.ps1`, `verify/v040-checkpoints.ps1` and the [large interruption check](../docs/snapshots.md#verification) after the CUDA build.
- For sampler or inspection changes, run [profile-replay.ps1](../verify/profile-replay.ps1) and [inspection.ps1](../verify/inspection.ps1). Check which [weights each operation uses](README.md#batch-geometry) when a moving average is present.
