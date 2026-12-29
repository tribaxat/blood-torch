# Worker guide for agents

Applies to `runtime/`. The root guide also applies. The protocol is documented in the [worker guide](README.md).

## Build and check

```powershell
pwsh -NoProfile -File runtime/build.ps1
pwsh -NoProfile -File verify/resume.ps1
```

For CUDA changes add `runtime/build.ps1 -Gpu` and the matching `verify/` script with `-Gpu`.

## Rules

- `worker.blood` is shared. `cpu/backend.blood` and `cuda/backend.blood` provide the same functions. Change both when the interface changes, then build both workers.
- `runtime/build.ps1` compiles copies in `runs/worker-cpu` and `runs/worker-cuda`. A new file here must be added to its copy list. Edit the sources, never the copies.
- Standard output carries one JSON reply per request line. Do not print anything else there.
- Existing requests keep their meaning and defaults. Add optional fields and document them in the [session protocol](README.md#session-protocol).
- A rejected `context` or live `restore` must leave the active job unchanged.
- CPU replay is exact. After a restore, the next step must reproduce the loss and the complete saved state. CUDA replay uses the tolerance in [snapshots](../docs/snapshots.md#verification).
- Saves never replace an existing file.
- The host owns documents, external sampling and schedules. Do not store them in a checkpoint.
- For a snapshot change, run `verify/snapshots.ps1`. It checks files from the v0.3.1 formats.
- For sampler or inspection changes, run [profile-replay.ps1](../verify/profile-replay.ps1) and [inspection.ps1](../verify/inspection.ps1). Check which [weights each operation uses](README.md#batch-geometry) when a moving average is present.
